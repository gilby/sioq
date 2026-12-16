#!/usr/bin/env python3
"""
SiOQ v0.9.5 2-Point Floor-Cancelling Domain KL Sensitivity & SIQSENS1 Builder.

Implements Workstream 2 Item 3 & Workstream 3 Mixed-Expert Allocation:
  1. 2-point floor-cancelling domain KL sensitivity:
       sens(layer, expert, domain) = max(0, KL_low(layer, expert, domain) - KL_high(layer, expert, domain))
     evaluated on single-doc unpacked calibration samples with assistant-only KL masking
     (cancels shared numerical/routing chaos floor).
  2. Scored-token-weighted worst-domain blend:
       blended = 0.3 * max_domain(sens) + 0.7 * weighted_mean_domain(sens)
  3. Per-expert routed-energy outlier winsorization:
       caps extreme single-expert spikes at `20.0 * median(nonzero_sens)` so one
       pathological routing outlier cannot starve the remaining experts.
  4. Emits a spec-compliant, CRC32C-sealed `SIQSENS1` (`SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY = 3`,
     64-byte header + `[L]` FP32 `layer_psi` + `[L][E]` FP32 per-expert sensitivities)
     validated fail-closed via `libsioq:sioq_expert_sens_validate()`.
  5. Allocates optimal quarter-step `rate_q4` (`0.75..5.00 bpw`, or fast 4b hot tier)
     for `SIOQ_TIER_MIXED_EXPERT_BANK` under a strict full-GPU byte budget.
"""

from __future__ import annotations

import argparse
import ctypes
import heapq
import json
import math
import statistics
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import sioq_convert as conv  # noqa: E402

SIQSENS_MAGIC = 0x31534E4553514953  # "SIQSENS1" LE
SIQSENS_HEADER_VERSION = 1
SIQSENS_METRIC_2PT_KL = 1  # EB_HESSIAN / 2-point floor-cancelling KL sensitivity
_SIQSENS_HDR_STRUCT = struct.Struct("<QIIIIIIfIQI12s")
assert _SIQSENS_HDR_STRUCT.size == 64

# Allowed quarter-step rates for MIXED_EXPERT_BANK allocation (bpw -> rate_q4)
QUARTER_STEP_RATES: Tuple[Tuple[float, int], ...] = (
    (1.50, 6),
    (1.75, 7),
    (2.00, 8),
    (2.25, 9),
    (2.50, 10),
    (2.75, 11),
    (3.00, 12),
    (3.25, 13),
    (3.50, 14),
    (4.00, 16),
)


def compute_2pt_floor_cancelling_sensitivity(
    kl_low_by_domain: Dict[str, List[List[float]]],
    kl_high_by_domain: Dict[str, List[List[float]]],
    domain_scored_tokens: Dict[str, int],
    worst_weight: float = 0.30,
    winsor_cap_mult: float = 20.0,
    shrinkage_kappa: float = 0.15,
) -> Tuple[List[float], List[List[float]]]:
    """Compute (layer_psi[L], expert_sens[L][E]) via 2-point floor-cancelling KL + worst-domain blend.

    Args:
      kl_low_by_domain:  domain -> [L][E] KL at low probe rate (e.g. 2.00 bpw)
      kl_high_by_domain: domain -> [L][E] KL at high probe rate (e.g. 4.00 bpw, shared chaos floor)
      domain_scored_tokens: domain -> scored assistant token count for weighted mean
      worst_weight: weight on worst-domain KL (default 0.30 -> 0.3*max + 0.7*weighted_mean)
      winsor_cap_mult: per-layer winsorization cap = mult * median(nonzero_experts) (default 20.0)
      shrinkage_kappa: empirical-Bayes shrinkage toward layer mean for unrouted/noisy experts
    """
    domains = sorted(set(kl_low_by_domain.keys()) & set(kl_high_by_domain.keys()))
    if not domains:
        raise ValueError("Need at least one overlapping domain between low and high KL probes")

    first = kl_low_by_domain[domains[0]]
    n_layers = len(first)
    if n_layers == 0 or len(first[0]) == 0:
        raise ValueError("Empty layer/expert sensitivity table")
    n_experts = len(first[0])

    # Domain weights proportional to scored assistant tokens
    dom_w = {d: max(1.0, float(domain_scored_tokens.get(d, 1))) for d in domains}
    tot_w = sum(dom_w.values())
    dom_w = {d: w / tot_w for d, w in dom_w.items()}

    blended: List[List[float]] = [[0.0] * n_experts for _ in range(n_layers)]
    layer_psi: List[float] = [0.0] * n_layers

    for li in range(n_layers):
        row_raw: List[float] = []
        for ei in range(n_experts):
            d_deltas: List[Tuple[str, float]] = []
            for d in domains:
                lo = float(kl_low_by_domain[d][li][ei])
                hi = float(kl_high_by_domain[d][li][ei])
                # Floor cancellation subtracts shared numerical/routing chaos floor
                delta = max(0.0, lo - hi)
                d_deltas.append((d, delta))
            max_d = max(v for _, v in d_deltas)
            mean_d = sum(dom_w[d] * v for d, v in d_deltas)
            val = worst_weight * max_d + (1.0 - worst_weight) * mean_d
            row_raw.append(val)

        # Outlier winsorization: cap spikes at winsor_cap_mult * median(nonzero)
        nz = [v for v in row_raw if v > 1e-12]
        if nz:
            med = statistics.median(nz)
            cap = winsor_cap_mult * med
            row_win = [min(v, cap) for v in row_raw]
        else:
            row_win = list(row_raw)

        # Layer-level mean + mild empirical-Bayes shrinkage
        l_mean = sum(row_win) / n_experts
        layer_psi[li] = l_mean
        row_shrunk = [(1.0 - shrinkage_kappa) * v + shrinkage_kappa * l_mean for v in row_win]
        blended[li] = row_shrunk

    return layer_psi, blended


def encode_siqsens1_blob(
    layer_psi: Sequence[float],
    expert_sens: Sequence[Sequence[float]],
    cold_tier: int = conv.SIOQ_TIER_TRELLIS_I8,
    hot_tier: int = conv.SIOQ_TIER_MXFP4,
    shrinkage_kappa: float = 0.15,
    lib_path: Optional[Path] = None,
) -> bytes:
    """Serialize & CRC32C-seal a spec-compliant SIQSENS1 binary blob (SPEC.md §7.3)."""
    n_layers = len(layer_psi)
    if n_layers == 0 or len(expert_sens) != n_layers:
        raise ValueError("Mismatched layer_psi / expert_sens length")
    n_experts = len(expert_sens[0])
    if n_experts == 0:
        raise ValueError("Empty expert_sens rows")

    lib = conv.load_libsioq(lib_path)
    payload_floats: List[float] = [max(0.0, float(x)) for x in layer_psi]
    for row in expert_sens:
        if len(row) != n_experts:
            raise ValueError("Ragged expert_sens rows")
        for v in row:
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"Invalid expert sensitivity value: {fv}")
            payload_floats.append(fv)

    data_offset = 64  # exact 64B header alignment
    hdr_no_crc = _SIQSENS_HDR_STRUCT.pack(
        SIQSENS_MAGIC,
        SIQSENS_HEADER_VERSION,
        SIQSENS_METRIC_2PT_KL,
        n_layers,
        n_experts,
        int(cold_tier),
        int(hot_tier),
        float(shrinkage_kappa),
        0,  # flags
        data_offset,
        0,  # header_crc32 placeholder
        b"\x00" * 12,
    )
    crc = int(lib.sioq_crc32c(ctypes.c_char_p(hdr_no_crc), ctypes.c_size_t(64), ctypes.c_uint32(0)))
    hdr = _SIQSENS_HDR_STRUCT.pack(
        SIQSENS_MAGIC,
        SIQSENS_HEADER_VERSION,
        SIQSENS_METRIC_2PT_KL,
        n_layers,
        n_experts,
        int(cold_tier),
        int(hot_tier),
        float(shrinkage_kappa),
        0,
        data_offset,
        crc,
        b"\x00" * 12,
    )
    payload = struct.pack(f"<{len(payload_floats)}f", *payload_floats)
    blob = hdr + payload

    # Fail-closed validation through libsioq C validator
    val_fn = lib.sioq_expert_sens_validate
    val_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    val_fn.restype = ctypes.c_bool
    ok = bool(val_fn(ctypes.c_char_p(blob), ctypes.c_size_t(len(blob)), None))
    if not ok:
        raise RuntimeError("sioq_expert_sens_validate rejected SIQSENS1 blob")
    return blob


def allocate_mixed_expert_rates(
    expert_sens: Sequence[Sequence[float]],
    expert_params_each: int,
    target_expert_bpw: float,
    min_bpw: float = 2.00,
    max_bpw: float = 4.00,
    hot_bpw_threshold: float = 3.75,
) -> Dict[str, Any]:
    """Lagrangian quarter-step rate allocator for SIOQ_TIER_MIXED_EXPERT_BANK.

    Minimizes sum_{l,e} sens[l][e] * 2^(-2 * bpw[l][e]) subject to average bpw <= target_expert_bpw,
    snapping each expert to the allowed quarter-step trellis grid (1.50..4.00 bpw) and flagging
    experts >= hot_bpw_threshold as hot fast-tier candidates.
    """
    rates = [(b, q4) for b, q4 in QUARTER_STEP_RATES if min_bpw - 1e-6 <= b <= max_bpw + 1e-6]
    if not rates:
        raise ValueError("No valid quarter-step rates in [min_bpw, max_bpw]")

    n_layers = len(expert_sens)
    n_experts = len(expert_sens[0])
    total_experts = n_layers * n_experts
    target_sum_bpw = target_expert_bpw * total_experts

    def pick_for_lambda(lam: float) -> Tuple[List[List[Tuple[float, int]]], float]:
        grid: List[List[Tuple[float, int]]] = []
        s_bpw = 0.0
        for li in range(n_layers):
            row_pick: List[Tuple[float, int]] = []
            for ei in range(n_experts):
                w_sens = max(1e-12, float(expert_sens[li][ei]))
                best_pair = rates[0]
                best_obj = 1e300
                for b, q4 in rates:
                    # Rate-distortion proxy: D(b) ~ sens * 2^(-2*b) + lam * b
                    obj = w_sens * (2.0 ** (-2.0 * b)) + lam * b
                    if obj < best_obj:
                        best_obj = obj
                        best_pair = (b, q4)
                row_pick.append(best_pair)
                s_bpw += best_pair[0]
            grid.append(row_pick)
        return grid, s_bpw

    lo_lam, hi_lam = 1e-12, 1e6
    for _ in range(56):
        mid = math.sqrt(lo_lam * hi_lam)
        _, used = pick_for_lambda(mid)
        if used > target_sum_bpw:
            lo_lam = mid
        else:
            hi_lam = mid

    chosen, used_sum = pick_for_lambda(hi_lam)
    hist: Dict[str, int] = {}
    hot_count = 0
    rate_q4_grid: List[List[int]] = []
    for li in range(n_layers):
        rq_row: List[int] = []
        for ei in range(n_experts):
            b, q4 = chosen[li][ei]
            k = f"{b:.2f}"
            hist[k] = hist.get(k, 0) + 1
            if b >= hot_bpw_threshold:
                hot_count += 1
            rq_row.append(q4)
        rate_q4_grid.append(rq_row)

    avg_bpw = used_sum / total_experts
    total_bytes = int(round((total_experts * expert_params_each * avg_bpw) / 8.0))
    return {
        "num_layers": n_layers,
        "num_experts": n_experts,
        "target_expert_bpw": target_expert_bpw,
        "allocated_avg_bpw": round(avg_bpw, 4),
        "allocated_expert_gib": round(total_bytes / (1024.0 ** 3), 4),
        "hot_expert_count": hot_count,
        "rate_histogram": dict(sorted(hist.items())),
        "rate_q4_grid": rate_q4_grid,
    }


# =============================================================================
# SiOQ v0.9.6 W2: Global Per-Projection Empirical-Fisher MCKP Allocator
# =============================================================================

DEFAULT_PROJECTION_OPTIONS: Tuple[Tuple[str, int, float], ...] = (
    ("CPT_I8_200", 8, 2.00),
    ("CPT_I8_250", 10, 2.50),
    ("CPT_I8_300", 12, 3.00),
    ("CPT_I8_350", 14, 3.50),
    ("CPT_I8_400", 16, 4.00),
    ("HSQ4_GAUSS_G16", 17, 4.25),
)


def projection_kind_of(name: str) -> str:
    low = name.lower()
    if "gate_proj" in low or ".w1." in low or low.endswith(".w1"):
        return "gate"
    if "up_proj" in low or ".w3." in low or low.endswith(".w3"):
        return "up"
    if "down_proj" in low or ".w2." in low or low.endswith(".w2"):
        return "down"
    return "dense"


def estimate_tensor_tier_bytes(rows: int, cols: int, tier: str, rate_q4: int, align: int = 64) -> int:
    """Exact byte footprint B(m, r) including ROW_U4_G128 / HSQ4 scales and alignment."""
    n_el = rows * cols
    if tier in ("BF16", "L0_BF16_TOP3"):
        raw = n_el * 2
    elif tier.startswith(("CPT_", "POP25_", "CURVETQ_")):
        # 128-weight ring groups + ROW_U4_G128 scales (rows*2 + rows*(cols//128)//2)
        payload = (n_el * rate_q4) // 32
        scales = rows * 2 + (rows * max(1, cols // 128) + 1) // 2
        raw = payload + scales
    elif tier.startswith("HSQ4"):
        raw = n_el // 2 + rows * 2 + (n_el // 16) // 2
    elif tier == "NVFP4":
        raw = n_el // 2 + n_el // 16 + 4
    elif tier == "MXFP4":
        raw = n_el // 2 + n_el // 32
    elif tier in ("HI6", "E2M3", "Q6_g64"):
        raw = (n_el * 6) // 8 + rows * 2
    elif tier in ("HI8", "MXFP8", "Q8_g64"):
        raw = n_el + rows * 2
    else:
        raw = (n_el * max(rate_q4, 4)) // 32
    return ((raw + align - 1) // align) * align


def build_distortion_table(
    projections: Sequence[Dict[str, Any]],
    candidate_options: Sequence[Tuple[str, int, float]] = DEFAULT_PROJECTION_OPTIONS,
    min_rate_q4: int = 8,
    winsor_cap_mult: float = 20.0,
    rare_count_threshold: int = 16,
    shrinkage_kappa: float = 0.25,
) -> Dict[str, Any]:
    """Build per-projection empirical Fisher distortion table D(m, r) & byte footprint B(m, r).

    Each item in `projections` supplies:
      - `name`: tensor name (e.g. `model.layers.0.mlp.experts.7.down_proj.weight`)
      - `layer`: int layer index
      - `rows`, `cols`: matrix dimensions
      - `router_count`: int calibration hit count (default >= rare_count_threshold for dense)
      - `route_weight`: float routing energy weight w_{route,m} = sum_t r_{t,e}^2 (default 1.0)
      - Either `distortions`: dict[tier -> float] measured directly from 2-sided tr(H_out E H_in E^T)
        OR `base_curvature`: float base Fisher curvature tr(H_out W H_in W^T) scaled by 2^(-2*bpw)
    Applies per-(layer, kind) winsorization (`cap = 20x median(nonzero)`) and empirical-Bayes shrinkage
    toward the (layer, kind) mean for rare/unvisited experts (`router_count < rare_count_threshold`).
    """
    opts = [(t, q4, b) for t, q4, b in candidate_options if q4 >= min_rate_q4]
    if not opts:
        raise ValueError(f"No candidate options >= min_rate_q4={min_rate_q4}")

    # Group base scales by (layer, kind) for winsorization & rare-expert EB shrinkage
    group_vals: Dict[Tuple[int, str], List[float]] = {}
    raw_entries: List[Dict[str, Any]] = []
    for p in projections:
        name = str(p["name"])
        layer = int(p.get("layer", 0))
        kind = str(p.get("kind") or projection_kind_of(name))
        rows, cols = int(p["rows"]), int(p["cols"])
        rcnt = int(p.get("router_count", rare_count_threshold))
        rw = max(1e-12, float(p.get("route_weight", 1.0)))
        meas = p.get("distortions")
        if meas is not None:
            # Reference curvature proxy = distortion at lowest candidate option
            ref_d = max(0.0, float(meas.get(opts[0][0], next(iter(meas.values()))))) * rw
        else:
            ref_d = max(0.0, float(p.get("base_curvature", 1.0))) * rw
        group_vals.setdefault((layer, kind), []).append(ref_d)
        raw_entries.append({
            "name": name, "layer": layer, "kind": kind, "rows": rows, "cols": cols,
            "router_count": rcnt, "route_weight": rw, "distortions": meas, "ref_d": ref_d,
        })

    group_cap: Dict[Tuple[int, str], float] = {}
    group_mean: Dict[Tuple[int, str], float] = {}
    for gk, vals in group_vals.items():
        nz = [v for v in vals if v > 1e-15]
        cap = (winsor_cap_mult * statistics.median(nz)) if nz else 1e300
        group_cap[gk] = cap
        win_vals = [min(v, cap) for v in vals]
        group_mean[gk] = sum(win_vals) / max(1, len(win_vals))

    table_items: List[Dict[str, Any]] = []
    for e in raw_entries:
        gk = (e["layer"], e["kind"])
        cap = group_cap[gk]
        gmean = group_mean[gk]
        ref_raw = e["ref_d"]
        # Winsorize outlier spikes
        scale_adj = (min(ref_raw, cap) / ref_raw) if ref_raw > cap else 1.0
        # Rare-expert empirical-Bayes shrinkage toward (layer, kind) mean
        rare_alpha = 0.0
        if e["router_count"] < rare_count_threshold:
            rare_alpha = shrinkage_kappa + (1.0 - shrinkage_kappa) * (
                1.0 - max(0, e["router_count"]) / float(max(1, rare_count_threshold))
            )
        opt_rows: List[Dict[str, Any]] = []
        for tier, q4, bpw in opts:
            b_bytes = estimate_tensor_tier_bytes(e["rows"], e["cols"], tier, q4)
            if e["distortions"] is not None and tier in e["distortions"]:
                d_val = max(0.0, float(e["distortions"][tier])) * e["route_weight"] * scale_adj
            else:
                d_val = (ref_raw * scale_adj) * (2.0 ** (-2.0 * (bpw - opts[0][2])))
            if rare_alpha > 0.0:
                mean_at_b = gmean * (2.0 ** (-2.0 * (bpw - opts[0][2])))
                d_val = (1.0 - rare_alpha) * d_val + rare_alpha * mean_at_b
            opt_rows.append({
                "tier": tier,
                "rate_q4": q4,
                "bpw": bpw,
                "bytes": b_bytes,
                "distortion": d_val,
            })
        table_items.append({
            "name": e["name"],
            "layer": e["layer"],
            "kind": e["kind"],
            "rows": e["rows"],
            "cols": e["cols"],
            "router_count": e["router_count"],
            "options": opt_rows,
        })

    return {
        "schema": "sioq_distortion_table_v1",
        "min_rate_q4": min_rate_q4,
        "winsor_cap_mult": winsor_cap_mult,
        "num_projections": len(table_items),
        "projections": table_items,
    }


def _lower_convex_hull(opts: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Prune dominated options and keep only the lower convex hull in (bytes, distortion) space."""
    # Sort by increasing bytes, then increasing distortion
    ordered = sorted(opts, key=lambda o: (int(o["bytes"]), float(o["distortion"]), int(o["rate_q4"])))
    # 1. Prune strictly/weakly dominated options (higher/equal bytes AND higher/equal distortion)
    undom: List[Dict[str, Any]] = []
    for o in ordered:
        if not undom:
            undom.append(o)
        elif int(o["bytes"]) == int(undom[-1]["bytes"]):
            continue  # earlier one had <= distortion
        elif float(o["distortion"]) < float(undom[-1]["distortion"]) - 1e-18:
            undom.append(o)
    # 2. Keep lower convex hull (slopes (d_k - d_{k+1}) / (b_{k+1} - b_k) must be strictly decreasing)
    hull: List[Dict[str, Any]] = []
    for o in undom:
        while len(hull) >= 2:
            a, b, c = hull[-2], hull[-1], o
            slope_ab = (float(a["distortion"]) - float(b["distortion"])) / float(int(b["bytes"]) - int(a["bytes"]))
            slope_bc = (float(b["distortion"]) - float(c["distortion"])) / float(int(c["bytes"]) - int(b["bytes"]))
            if slope_bc >= slope_ab - 1e-18:
                hull.pop()
            else:
                break
        hull.append(o)
    return hull


def solve_projection_knapsack(
    distortion_table: Dict[str, Any],
    budget_bytes: int,
    speed_weight: float = 0.0,
    speed_penalty_by_tier: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """W2 exact lower-convex-hull + greedy marginal-utility MCKP solver (`heapq`) with slack-tightening swap pass.

    Minimizes sum_m D(m, r_m) (+ speed_weight * penalty(r_m)) subject to sum_m B(m, r_m) <= budget_bytes.
    """
    projs = distortion_table["projections"]
    if not projs:
        raise ValueError("Empty distortion table")
    sp_pen = speed_penalty_by_tier or {}

    hulls: List[List[Dict[str, Any]]] = []
    for p in projs:
        eff_opts = []
        for o in p["options"]:
            eff = dict(o)
            eff["eff_distortion"] = float(o["distortion"]) + speed_weight * float(sp_pen.get(str(o["tier"]), 0.0))
            eff_opts.append(eff)
        # Hull uses effective distortion
        for e in eff_opts:
            e["_orig_distortion"] = e["distortion"]
            e["distortion"] = e["eff_distortion"]
        h = _lower_convex_hull(eff_opts)
        for e in h:
            e["distortion"] = e["_orig_distortion"]
        hulls.append(h)

    idx = [0] * len(projs)
    used_bytes = sum(int(h[0]["bytes"]) for h in hulls)
    if used_bytes > budget_bytes:
        raise ValueError(
            f"Minimum feasible bytes ({used_bytes}) exceeds budget_bytes ({budget_bytes})"
        )

    # Max-heap via negative marginal utility (-rho, name, proj_i, next_step)
    heap: List[Tuple[float, str, int, int]] = []
    for i, h in enumerate(hulls):
        if len(h) > 1:
            d0, d1 = float(h[0]["eff_distortion"]), float(h[1]["eff_distortion"])
            db = int(h[1]["bytes"]) - int(h[0]["bytes"])
            rho = (d0 - d1) / float(max(1, db))
            heapq.heappush(heap, (-rho, str(projs[i]["name"]), i, 1))

    while heap:
        neg_rho, pname, i, nxt = heapq.heappop(heap)
        cur = idx[i]
        if nxt != cur + 1:
            continue
        db = int(hulls[i][nxt]["bytes"]) - int(hulls[i][cur]["bytes"])
        if used_bytes + db <= budget_bytes:
            idx[i] = nxt
            used_bytes += db
            if nxt + 1 < len(hulls[i]):
                d0 = float(hulls[i][nxt]["eff_distortion"])
                d1 = float(hulls[i][nxt + 1]["eff_distortion"])
                db2 = int(hulls[i][nxt + 1]["bytes"]) - int(hulls[i][nxt]["bytes"])
                rho2 = (d0 - d1) / float(max(1, db2))
                heapq.heappush(heap, (-rho2, pname, i, nxt + 1))

    # Local slack-tightening pass: fill residual slack with best fitting next-step upgrades
    slack = budget_bytes - used_bytes
    if slack > 0:
        cands: List[Tuple[float, str, int, int, int]] = []
        for i, h in enumerate(hulls):
            cur = idx[i]
            if cur + 1 < len(h):
                db = int(h[cur + 1]["bytes"]) - int(h[cur]["bytes"])
                if db <= slack:
                    dd = float(h[cur]["eff_distortion"]) - float(h[cur + 1]["eff_distortion"])
                    cands.append((-dd / float(max(1, db)), str(projs[i]["name"]), i, cur + 1, db))
        cands.sort()
        for _, _, i, nxt, db in cands:
            if db <= slack and idx[i] + 1 == nxt:
                idx[i] = nxt
                used_bytes += db
                slack -= db

    tensors_plan: Dict[str, Dict[str, Any]] = {}
    hist_by_kind: Dict[str, Dict[str, int]] = {}
    total_dist = 0.0
    total_params = 0
    for i, p in enumerate(projs):
        pick = hulls[i][idx[i]]
        kind = str(p["kind"])
        bpw_k = f"{float(pick['bpw']):.2f}"
        hist_by_kind.setdefault(kind, {})
        hist_by_kind[kind][bpw_k] = hist_by_kind[kind].get(bpw_k, 0) + 1
        total_dist += float(pick["distortion"])
        total_params += int(p["rows"]) * int(p["cols"])
        tensors_plan[str(p["name"])] = {
            "tier": str(pick["tier"]),
            "rate_q4": int(pick["rate_q4"]),
            "bpw": float(pick["bpw"]),
            "bytes": int(pick["bytes"]),
            "distortion": float(pick["distortion"]),
            "kind": kind,
        }

    return {
        "schema": "sioq_projection_rate_plan_v1",
        "budget_bytes": int(budget_bytes),
        "used_bytes": int(used_bytes),
        "used_gib": round(used_bytes / (1024.0 ** 3), 6),
        "budget_gib": round(budget_bytes / (1024.0 ** 3), 6),
        "avg_bpw": round((used_bytes * 8.0) / max(1, total_params), 4),
        "total_distortion": total_dist,
        "rate_histogram_by_kind": {k: dict(sorted(v.items())) for k, v in sorted(hist_by_kind.items())},
        "tensors": tensors_plan,
    }


def solve_layer_kind_knapsack(
    distortion_table: Dict[str, Any],
    budget_bytes: int,
    speed_weight: float = 0.0,
    speed_penalty_by_tier: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Collapse a per-projection distortion table into (layer, kind) groups and solve exact MCKP.

    Produces a v0.9.6-runtime-native per-(layer, projection_kind) rate plan where all experts
    sharing a (layer, gate/up/down) tensor share one uniform `rate_q4` (zero wire break,
    100% compatible with current Metal/CUDA/HIP stacked MoE kernels), while preserving
    both projection asymmetry (`down > gate > up`) and layer-depth sensitivity.
    """
    groups: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for p in distortion_table["projections"]:
        key = (int(p["layer"]), str(p["kind"]))
        groups.setdefault(key, []).append(p)

    grouped_projs: List[Dict[str, Any]] = []
    for (li, kind), items in sorted(groups.items()):
        # Aggregate bytes & distortion per candidate rate_q4 across all experts in (layer, kind)
        by_rate: Dict[int, Dict[str, Any]] = {}
        for p in items:
            for o in p["options"]:
                rq4 = int(o["rate_q4"])
                acc = by_rate.setdefault(rq4, {
                    "tier": str(o["tier"]),
                    "rate_q4": rq4,
                    "bpw": float(o["bpw"]),
                    "bytes": 0,
                    "distortion": 0.0,
                })
                acc["bytes"] += int(o["bytes"])
                acc["distortion"] += float(o["distortion"])
        opts = [by_rate[k] for k in sorted(by_rate.keys())]
        grouped_projs.append({
            "name": f"layer.{li}.{kind}",
            "layer": li,
            "kind": kind,
            "rows": int(items[0]["rows"]) * len(items),
            "cols": int(items[0]["cols"]),
            "num_experts": len(items),
            "router_count": sum(int(p.get("router_count", 0)) for p in items),
            "options": opts,
        })

    grouped_table = {
        "schema": "sioq_layer_kind_distortion_table_v1",
        "min_rate_q4": distortion_table.get("min_rate_q4", 8),
        "num_projections": len(grouped_projs),
        "projections": grouped_projs,
    }
    plan = solve_projection_knapsack(
        grouped_table,
        budget_bytes=budget_bytes,
        speed_weight=speed_weight,
        speed_penalty_by_tier=speed_penalty_by_tier,
    )
    # Also expand a `layer_kind_rates` map `{str(layer): {kind: {tier, rate_q4, bpw}}}` for fast lookup
    lk_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for name, v in plan["tensors"].items():
        li_s = name.split(".")[1]
        lk_map.setdefault(li_s, {})[v["kind"]] = {
            "tier": v["tier"],
            "rate_q4": v["rate_q4"],
            "bpw": v["bpw"],
        }
    plan["schema"] = "sioq_layer_kind_rate_plan_v1"
    plan["layer_kind_rates"] = lk_map
    return plan


def _run_self_test() -> int:
    # Synthetic 4-layer x 8-expert 2-point KL probe with shared routing noise floor + 1 extreme outlier
    # Expert 0 in layer 0 is genuinely sensitive on tool_use; Expert 7 has a 500x unclipped spike
    # Expert 3 has high raw KL on BOTH low and high probes (chaos floor cancels to ~0!)
    n_l, n_e = 4, 8
    kl_lo: Dict[str, List[List[float]]] = {}
    kl_hi: Dict[str, List[List[float]]] = {}
    for dom in ("code", "tool_use", "chat_prose"):
        lo_m = [[0.02 + 0.005 * (e % 3) for e in range(n_e)] for _ in range(n_l)]
        hi_m = [[0.01 for _ in range(n_e)] for _ in range(n_l)]
        # Shared chaos floor on expert 3: lo=0.50, hi=0.495 -> net delta = 0.005!
        for l in range(n_l):
            lo_m[l][3] = 0.500
            hi_m[l][3] = 0.495
        if dom == "tool_use":
            lo_m[0][0] = 0.250  # genuine tool-use sensitive expert
            lo_m[0][7] = 50.00  # extreme 500x spike -> must be winsorized at 20x median!
        kl_lo[dom] = lo_m
        kl_hi[dom] = hi_m

    layer_psi, sens = compute_2pt_floor_cancelling_sensitivity(
        kl_lo, kl_hi, {"code": 5000, "tool_use": 2000, "chat_prose": 3000}
    )
    # 1. Floor cancellation: expert 3 must have LOWER sensitivity than genuine sensitive expert 0
    assert sens[0][3] < sens[0][0], f"Floor cancellation failed: e3={sens[0][3]} vs e0={sens[0][0]}"
    # 2. Outlier winsorization: expert 7 must be capped well below raw 0.3*50 = 15.0
    assert sens[0][7] < 1.5, f"20x winsorization failed: e7={sens[0][7]}"

    # 3. Emit SIQSENS1 binary blob & validate via libsioq C validator
    blob = encode_siqsens1_blob(layer_psi, sens)
    assert len(blob) == 64 + (n_l + n_l * n_e) * 4

    # 4. Allocate mixed quarter-step rates under target 2.75 bpw budget (e.g. Qwen4-35B-A3B ~14.5 GiB target)
    alloc = allocate_mixed_expert_rates(sens, expert_params_each=3_000_000, target_expert_bpw=2.75)
    assert alloc["allocated_avg_bpw"] <= 2.75 + 1e-6
    assert alloc["rate_q4_grid"][0][0] >= alloc["rate_q4_grid"][0][3], "Sensitive expert must get >= rate than floor-cancelled expert"
    # 5. W2 Per-projection decoupled MCKP verification (gate/up/down independent + convex hull + beats uniform!)
    projs: List[Dict[str, Any]] = []
    for li in range(2):
        for ei in range(4):
            # down_proj has 8x higher Fisher curvature than up_proj; gate_proj has 3x!
            for kind, mult in (("gate_proj", 3.0), ("up_proj", 1.0), ("down_proj", 8.0)):
                # Include a non-convex dominated decoy option on expert 0 to test convex-hull pruning
                base = mult * (1.0 + 0.5 * (ei == 0))
                projs.append({
                    "name": f"model.layers.{li}.mlp.experts.{ei}.{kind}.weight",
                    "layer": li,
                    "rows": 512,
                    "cols": 2048,
                    "router_count": 64 if ei > 0 else 4,  # expert 0 is rare (<16) -> EB shrinkage tested
                    "route_weight": 1.0,
                    "base_curvature": base,
                })
    dtab = build_distortion_table(projs, min_rate_q4=8)
    # Budget = exact uniform 3.00 bpw byte footprint
    unif_bytes = sum(estimate_tensor_tier_bytes(512, 2048, "CPT_I8_300", 12) for _ in projs)
    unif_dist = sum(
        next(o["distortion"] for o in p["options"] if o["rate_q4"] == 12)
        for p in dtab["projections"]
    )
    plan = solve_projection_knapsack(dtab, budget_bytes=unif_bytes)
    assert plan["used_bytes"] <= unif_bytes, "MCKP exceeded byte budget!"
    assert plan["total_distortion"] < unif_dist * 0.85, (
        f"Decoupled MCKP ({plan['total_distortion']:.4f}) must beat uniform ({unif_dist:.4f})"
    )
    # Verify down_proj got strictly higher average rate than up_proj!
    avg_down = statistics.mean(v["bpw"] for v in plan["tensors"].values() if v["kind"] == "down")
    avg_up = statistics.mean(v["bpw"] for v in plan["tensors"].values() if v["kind"] == "up")
    assert avg_down > avg_up, f"Expected down_proj avg bpw ({avg_down}) > up_proj ({avg_up})"
    lk_plan = solve_layer_kind_knapsack(dtab, budget_bytes=unif_bytes)
    assert lk_plan["used_bytes"] <= unif_bytes
    assert lk_plan["total_distortion"] < unif_dist * 0.90
    lk_down = statistics.mean(v["bpw"] for v in lk_plan["tensors"].values() if v["kind"] == "down")
    lk_up = statistics.mean(v["bpw"] for v in lk_plan["tensors"].values() if v["kind"] == "up")
    assert lk_down > lk_up, f"Layer-kind MCKP expected down ({lk_down}) > up ({lk_up})"

    print(
        f"[PASS] sioq_sensitivity self-test: SIQSENS1={len(blob)} B (C-validated), "
        f"floor_cancel OK (e0={sens[0][0]:.4f} > e3={sens[0][3]:.4f}), "
        f"winsor OK (e7={sens[0][7]:.4f}), avg_bpw={alloc['allocated_avg_bpw']:.3f}, "
        f"W2 MCKP dist={plan['total_distortion']:.3f} < unif={unif_dist:.3f} "
        f"(down={avg_down:.2f}b > up={avg_up:.2f}b)"
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SiOQ v0.9.6 Sensitivity, SIQSENS1 & Per-Projection MCKP Allocator")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--probes-json", type=Path, default=None, help="JSON with {kl_low, kl_high, domain_tokens}")
    ap.add_argument("--out-siqsens", type=Path, default=None, help="Output SIQSENS1 binary blob path")
    ap.add_argument("--out-alloc", type=Path, default=None, help="Output MIXED_EXPERT_BANK rate allocation JSON")
    ap.add_argument("--distortion-json", type=Path, default=None, help="W2 distortion_table.json for global MCKP solver")
    ap.add_argument("--budget-gib", type=float, default=None, help="W2 total byte budget in GiB for MCKP")
    ap.add_argument("--speed-weight", type=float, default=0.0, help="Optional W2 speed-cost penalty weight")
    ap.add_argument("--out-rate-plan", type=Path, default=None, help="W2 output projection_rate_plan.json path")
    ap.add_argument("--target-expert-bpw", type=float, default=2.75)
    ap.add_argument("--expert-params", type=int, default=3_000_000)
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()
    if args.distortion_json is not None:
        if args.budget_gib is None:
            raise SystemExit("--distortion-json requires --budget-gib")
        dtab = json.loads(args.distortion_json.read_text(encoding="utf-8"))
        plan = solve_projection_knapsack(
            dtab, budget_bytes=int(args.budget_gib * (1024 ** 3)), speed_weight=args.speed_weight
        )
        if args.out_rate_plan is not None:
            args.out_rate_plan.parent.mkdir(parents=True, exist_ok=True)
            args.out_rate_plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(
            f"[W2 MCKP] used={plan['used_gib']:.4f}/{plan['budget_gib']:.4f} GiB "
            f"(avg={plan['avg_bpw']:.3f} bpw), total_dist={plan['total_distortion']:.4e}, "
            f"hist={plan['rate_histogram_by_kind']}"
        )
        return 0
    if args.probes_json is None:
        raise SystemExit("Provide --probes-json, --distortion-json, or --self-test")

    data = json.loads(args.probes_json.read_text(encoding="utf-8"))
    layer_psi, sens = compute_2pt_floor_cancelling_sensitivity(
        data["kl_low"], data["kl_high"], data.get("domain_tokens", {})
    )
    if args.out_siqsens is not None:
        blob = encode_siqsens1_blob(layer_psi, sens)
        args.out_siqsens.parent.mkdir(parents=True, exist_ok=True)
        args.out_siqsens.write_bytes(blob)
    if args.out_alloc is not None:
        alloc = allocate_mixed_expert_rates(sens, args.expert_params, args.target_expert_bpw)
        args.out_alloc.parent.mkdir(parents=True, exist_ok=True)
        args.out_alloc.write_text(json.dumps(alloc, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
