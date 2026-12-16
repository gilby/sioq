#!/usr/bin/env python3
"""
SiOQ v0.9.1 Lock-Aware Distributed & Multi-Worker Layer-Sharded Packer (`sioq_pack_dist.py`).

Partitions safetensors layers across either:
  - Local parallel workers (`--local-workers N`, zero-SSH multi-process), or
  - Remote cluster nodes (`--workers nodeA:weight,nodeB:weight --lock-owner <owner>`)
    with strict pre-flight verification against atomic lock files in
    `--lock-dir` / `$SIOQ_LOCK_DIR` (default `/tmp/sioq-node-locks/<node>.lock`;
    refuses unlocked or foreign-locked nodes!).

All workers stage atomic SHA-256-verified `.part` blobs into `--work-dir/parts/`, and
the final assembly pass produces a `.sioq` container with bit-identical `weights_sha256`
to a single-node uninterrupted run.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import sioq_pack_model as pm  # noqa: E402

LOCK_DIR = Path(os.environ.get("SIOQ_LOCK_DIR", "/tmp/sioq-node-locks"))


def discover_layer_keys(input_path: Union[str, Path]) -> List[int]:
    """Scan safetensors headers only (zero payload read) and return sorted unique layer keys."""
    keys: Set[int] = set()
    for sf in pm._iter_safetensors_files(input_path):
        with open(sf, "rb") as f:
            hdr_len = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        for name in hdr:
            if name == "__metadata__":
                continue
            keys.add(pm._tensor_layer_key(name))
    return sorted(keys)


def partition_layers(layer_keys: Sequence[int], weights: Sequence[int]) -> List[List[int]]:
    """Deterministically partition layer keys across workers proportional to integer weights."""
    if not weights or any(w <= 0 for w in weights):
        raise ValueError("Worker weights must be positive integers")
    n_workers = len(weights)
    buckets: List[List[int]] = [[] for _ in range(n_workers)]
    # Greedy lowest-normalized-load assignment keeps layer shards balanced
    loads = [0.0] * n_workers
    for lk in layer_keys:
        best_i = min(range(n_workers), key=lambda i: (loads[i] / weights[i], i))
        buckets[best_i].append(lk)
        loads[best_i] += 1.0
    return buckets


def verify_node_lock(node: str, expected_owner: str, lock_dir: Path = LOCK_DIR) -> Dict[str, Any]:
    """Fail-closed check that `node` holds a live unexpired lock owned by `expected_owner`."""
    lfile = lock_dir / f"{node}.lock"
    if not lfile.is_file():
        raise PermissionError(
            f"Node '{node}' is NOT locked ({lfile} missing). Acquire via scripts/node_lock.sh first."
        )
    data = json.loads(lfile.read_text(encoding="utf-8"))
    now = int(time.time())
    owner = str(data.get("owner", ""))
    exp = int(data.get("expires_at", 0))
    if owner != expected_owner:
        raise PermissionError(f"Node '{node}' is locked by '{owner}', not '{expected_owner}'.")
    if exp <= now:
        raise PermissionError(f"Node '{node}' lock expired at {exp} (now={now}). Renew before dispatching.")
    return data


def _format_layer_spec(layers: Sequence[int]) -> str:
    return ",".join(str(x) for x in layers)


def pack_distributed_local(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    work_dir: Union[str, Path],
    num_workers: int = 2,
    abi: str = "canonical",
    recipe: Optional[str] = None,
    dense_tier: Optional[str] = None,
    expert_tier: Optional[str] = None,
    state_bits: int = 12,
    use_gpu: bool = False,
    hessian_diag_path: Optional[Union[str, Path]] = None,
    hessian_full_path: Optional[Union[str, Path]] = None,
    hessian_passes: Optional[int] = None,
    trellis_scale: str = "tile128",
    rate_plan_path: Optional[Union[str, Path]] = None,
    optimize: Optional[str] = None,
    role: str = "target",
    target_sioq_path: Optional[Union[str, Path]] = None,
    heal_scales_out: Optional[Union[str, Path]] = None,
    shard_gib: float = 16.0,
    verify: bool = True,
    lib_path: Optional[Union[str, Path]] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run N independent local worker subprocesses over disjoint layer shards, then assemble."""
    layer_keys = discover_layer_keys(input_path)
    n_w = max(1, min(num_workers, len(layer_keys)))
    buckets = partition_layers(layer_keys, [1] * n_w)
    work_p = Path(work_dir)
    work_p.mkdir(parents=True, exist_ok=True)

    script = str(TOOLS_DIR / "sioq_pack_model.py")

    def _run_worker(idx: int, lks: List[int]) -> Tuple[int, int]:
        if not lks:
            return idx, 0
        cmd = [
            sys.executable,
            script,
            "--input", str(input_path),
            "--output", str(output_dir),
            "--abi", abi,
            "--work-dir", str(work_p),
            "--resume",
            "--stage-only",
            f"--only-layers={_format_layer_spec(lks)}",
            "--state-bits", str(state_bits),
            "--quiet",
        ]
        if recipe:
            cmd += ["--recipe", recipe]
        if dense_tier:
            cmd += ["--dense-tier", dense_tier]
        if expert_tier:
            cmd += ["--expert-tier", expert_tier]
        if use_gpu:
            cmd += ["--gpu"]
        if hessian_diag_path:
            cmd += ["--hessian-diag", str(hessian_diag_path)]
        if hessian_full_path:
            cmd += ["--hessian-full", str(hessian_full_path)]
        if hessian_passes is not None:
            cmd += ["--hessian-passes", str(hessian_passes)]
        if trellis_scale and trellis_scale != "tile128":
            cmd += ["--trellis-scale", str(trellis_scale)]
        if rate_plan_path:
            cmd += ["--rate-plan-json", str(rate_plan_path)]
        if optimize:
            cmd += ["--optimize", str(optimize)]
        if role and role != "target":
            cmd += ["--role", str(role)]
        if target_sioq_path:
            cmd += ["--target-sioq", str(target_sioq_path)]
        if lib_path:
            cmd += ["--lib", str(lib_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Worker {idx} failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
        return idx, len(lks)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_w) as pool:
        futs = [pool.submit(_run_worker, i, b) for i, b in enumerate(buckets)]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    # Deterministic final assembly streaming all verified .part files
    res = pm.pack_safetensors_model_to_sioq(
        input_path=input_path,
        output_dir=output_dir,
        abi=abi,
        recipe=recipe,
        dense_tier=dense_tier,
        expert_tier=expert_tier,
        shard_gib=shard_gib,
        verify=verify,
        lib_path=lib_path,
        quiet=quiet,
        work_dir=work_p,
        resume=True,
        stage_only=False,
        state_bits=state_bits,
        use_gpu=use_gpu,
        hessian_diag_path=hessian_diag_path,
        hessian_full_path=hessian_full_path,
        hessian_passes=hessian_passes,
        trellis_scale=trellis_scale,
        rate_plan_path=rate_plan_path,
        optimize=optimize,
        role=role,
        target_sioq_path=target_sioq_path,
        heal_scales_out=heal_scales_out,
    )
    res["distributed_workers"] = n_w
    res["layer_buckets"] = buckets
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SiOQ v0.9.1 Lock-Aware Distributed Layer-Sharded Packer")
    ap.add_argument("--input", required=True, help="Input safetensors file or checkpoint directory")
    ap.add_argument("--output", required=True, help="Output .sioq directory")
    ap.add_argument("--work-dir", required=True, help="Shared staging directory for atomic .part files")
    ap.add_argument("--abi", choices=sorted(pm.ABI_NAME_TO_ENUM.keys()), default="canonical")
    ap.add_argument("--recipe", choices=sorted(pm.RECIPE_DEFAULTS.keys()), default=None)
    ap.add_argument("--dense-tier", choices=list(pm.SUPPORTED_TIERS), default=None)
    ap.add_argument("--expert-tier", choices=list(pm.SUPPORTED_TIERS), default=None)
    ap.add_argument("--state-bits", type=int, choices=(12, 16), default=12)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--hessian-diag", default=None, help="Optional JSON mapping tensor names to per-channel diagonal Hessian E[x_j^2]")
    ap.add_argument("--hessian-full", default=None, help="Optional .npz full Hessian archive (<name>.H + <name>.H_out)")
    ap.add_argument("--hessian-passes", type=int, default=None, help="Number of monotone 2-sided LDLQ passes (default: 2 for quality/both)")
    ap.add_argument("--trellis-scale", choices=list(pm.TRELLIS_SCALE_MODES), default="tile128", help="Trellis scale layout (tile128, row-u4-g128, g128-f16)")
    ap.add_argument("--rate-plan-json", default=None, help="W2 per-projection MCKP rate plan JSON")
    ap.add_argument("--optimize", choices=("both", "speed", "quality", "balanced"), default=None)
    ap.add_argument("--role", choices=("target", "drafter"), default="target")
    ap.add_argument("--target-sioq", default=None)
    ap.add_argument("--heal-scales", default=None, help="Optional output path for post-pack .sioq-scales calibration overlay")
    ap.add_argument("--local-workers", type=int, default=2, help="Number of local worker processes")
    ap.add_argument("--workers", default=None, help="Comma-separated remote node:weight list (requires --lock-owner)")
    ap.add_argument("--lock-owner", default=None, help="Required lock owner string when --workers is set")
    ap.add_argument("--lock-dir", default=str(LOCK_DIR), help="Directory containing <node>.lock files (default: $SIOQ_LOCK_DIR or /tmp/sioq-node-locks)")
    ap.add_argument("--shard-gib", type=float, default=16.0)
    ap.add_argument("--no-verify", dest="verify", action="store_false")
    ap.add_argument("--lib", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.workers:
        if not args.lock_owner:
            raise SystemExit("--workers requires --lock-owner to verify atomic node locks")
        lock_dir_p = Path(args.lock_dir)
        parsed: List[Tuple[str, int]] = []
        for item in args.workers.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" in item:
                node, w_str = item.split(":", 1)
                weight = int(w_str)
            else:
                node, weight = item, 1
            verify_node_lock(node, args.lock_owner, lock_dir=lock_dir_p)
            parsed.append((node, weight))
        lks = discover_layer_keys(args.input)
        buckets = partition_layers(lks, [w for _, w in parsed])
        plan = {
            "lock_owner": args.lock_owner,
            "workers": [
                {"node": n, "weight": w, "layers": b, "layer_spec": _format_layer_spec(b)}
                for (n, w), b in zip(parsed, buckets)
            ],
        }
        print(json.dumps(plan, indent=2))
        return 0

    res = pack_distributed_local(
        input_path=args.input,
        output_dir=args.output,
        work_dir=args.work_dir,
        num_workers=args.local_workers,
        abi=args.abi,
        recipe=args.recipe,
        dense_tier=args.dense_tier,
        expert_tier=args.expert_tier,
        state_bits=args.state_bits,
        use_gpu=args.gpu,
        hessian_diag_path=args.hessian_diag,
        hessian_full_path=args.hessian_full,
        hessian_passes=args.hessian_passes,
        trellis_scale=args.trellis_scale,
        rate_plan_path=args.rate_plan_json,
        optimize=args.optimize,
        role=args.role,
        target_sioq_path=args.target_sioq,
        heal_scales_out=args.heal_scales,
        shard_gib=args.shard_gib,
        verify=args.verify,
        lib_path=args.lib,
        quiet=args.quiet,
    )
    if not args.quiet:
        print(
            f"[SiOQ Dist] Assembled {res['tensor_count']} tensors via {res['distributed_workers']} workers "
            f"(resumed={res['resumed_count']}, weights_sha256={res['weights_sha256'][:16]}...)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
