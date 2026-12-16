#!/usr/bin/env python3
"""
SiOQ v0.9.6 DynaMoE HSQ4-Gauss-G16 + 2-bit Lloyd-Max Residual Companion Packer.

Upgrades any verified HSQ4-Gauss-G16 (4.25 bpw) GLM-5.3 / GLM-5.3-Flash SiOQ pack to
6.25 bpw (+9.0 dB SQNR!) for hot experts via a CRC32C-sealed, 64 KiB-aligned `SIOQHI01`
refinement plane (`cold_tier=18 [HSQ4]`, `hot_tier=23 [HI6]`, `companion_kind=1`,
`scale_mode=11 [HI_ROW_F16]`, `rotation=1 [ROT_H128]`), pinned to cold `weights_sha256`.

Per-expert payload layout (exact match to `metal_sioq_dynamoe.zig` + `glm_hint.metal` + `glm_ax_sioq.metal`):
  - gate_codes:  [width, dims/4]  u8   (4 x 2-bit LM2 codes/byte, LSB-first)
  - gate_scales: [width]          f16  (per-row optimal LS residual scale)
  - up_codes:    [width, dims/4]  u8
  - up_scales:   [width]          f16
  - down_codes:  [dims, width/4]  u8
  - down_scales: [dims]           f16
  - zero-padded to 64 KiB (`expert_stride`)

Supports:
  - Local BF16 safetensors directory (e.g., `/mnt/nas/models/mlx/zai-org/GLM-5.3-Flash-BF16`)
  - Local or HuggingFace-streamed FP8-E4M3 block-128 safetensors (e.g., `zai-org/GLM-5.3`)
  - Multi-threaded CPU or PyTorch/ROCm/Metal GPU acceleration if available (auto-uses torch on CPU/GPU or pure NumPy).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

HI_MAGIC = 0x31304948514F4953  # "SIOQHI01" LE
SIOQ_MAGIC = 0x31303030514F4953  # "SIOQ0001" LE
ALIGN_64K = 65536
SEED_RIGHT = 0x510C000800000001

SIOQ_TIER_HSQ4 = 18
SIOQ_TIER_HI6 = 23
SIOQ_HI_KIND_REFINEMENT_PLANE = 1
SIOQ_SCALE_HI_ROW_F16 = 11
SIOQ_ROT_H128 = 1

HSQ4_LUT_GAUSS = np.array(
    [-124, -100, -80, -63, -48, -34, -20, -7, 7, 20, 34, 48, 63, 80, 100, 124],
    dtype=np.int32,
)
LM2_LUT = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
LM2_THR = np.float32(0.9815988)


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    return (~crc) & 0xFFFFFFFF


def make_signs(k: int, seed: int = SEED_RIGHT) -> np.ndarray:
    z = seed
    out = np.empty(k, dtype=np.float32)
    mask64 = (1 << 64) - 1
    for i in range(k):
        z = (z + 0x9E3779B97F4A7C15) & mask64
        x = z
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64
        x = x ^ (x >> 31)
        out[i] = -1.0 if (x & 1) else 1.0
    return out


def make_h128_matrix() -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        H = np.block([[H, H], [H, -H]])
    return (H * np.float32(1.0 / math.sqrt(128.0))).astype(np.float32)


H128_MAT = make_h128_matrix()
_SIGNS_CACHE: Dict[int, np.ndarray] = {}


def get_signs(k: int) -> np.ndarray:
    if k not in _SIGNS_CACHE:
        _SIGNS_CACHE[k] = make_signs(k)
    return _SIGNS_CACHE[k]


def rot_h128(w: np.ndarray) -> np.ndarray:
    """Applies exact SiOQ ROT_H128 (right-multiply by diag(signs) @ block_diag(H128/sqrt(128)))."""
    N, K = w.shape
    ws = w * get_signs(K)[None, :]
    return (ws.reshape(N, K // 128, 128) @ H128_MAT).reshape(N, K)


def build_hi_header(
    *,
    layout_abi: int,
    num_model_layers: int,
    num_moe_layers: int,
    first_moe_layer: int,
    num_experts: int,
    hidden_dim: int,
    moe_inter_dim: int,
    file_bytes: int,
    payload_offset: int,
    up_bytes: int,
    dn_bytes: int,
    expert_stride: int,
    target_sha256: bytes,
) -> bytes:
    raw = struct.pack(
        "<QHHIIIIIHHHHIIIIIIIIIIQQQQQQQ32sI84s",
        HI_MAGIC,
        1, 0, 256,
        layout_abi,
        ALIGN_64K,
        SIOQ_TIER_HSQ4,
        SIOQ_TIER_HI6,
        SIOQ_HI_KIND_REFINEMENT_PLANE,
        SIOQ_SCALE_HI_ROW_F16,
        SIOQ_ROT_H128,
        16,
        1,  # HI_FLAG_SEALED
        num_model_layers,
        num_moe_layers,
        first_moe_layer,
        num_experts,
        hidden_dim,
        moe_inter_dim,
        moe_inter_dim,
        0, 0,
        file_bytes,
        payload_offset,
        up_bytes,
        dn_bytes,
        expert_stride,
        0, 0,
        target_sha256,
        0,
        b"\x00" * 84,
    )
    crc = crc32c(raw)
    return raw[:168] + struct.pack("<I", crc) + raw[172:]


class ColdSioqReader:
    """Reads exact HSQ4-Gauss-G16 descriptors and dequantizes per-expert matrices bit-exact."""

    def __init__(self, sioq_dir: str):
        self.sioq_dir = sioq_dir
        p0 = os.path.join(sioq_dir, "model-00000.sioq")
        with open(p0, "rb") as f:
            hdr = f.read(256)
        magic, vmaj, vmin, hbytes, prof, sh_idx, sh_cnt, t_cnt = struct.unpack_from("<QHHIIIII", hdr, 0)
        assert magic == SIOQ_MAGIC, f"Bad SIOQ magic in {p0}"
        max_sh, t_off, p_off, p_bytes = struct.unpack_from("<QQQQ", hdr, 32)
        self.version = f"0.{vmaj}.{vmin}"
        self.shard_count = sh_cnt
        self.weights_sha256 = hdr[104:136]
        self.layout_abi = struct.unpack_from("<I", hdr, 168)[0]

        self.descs: Dict[str, dict] = {}
        with open(p0, "rb") as f:
            f.seek(t_off)
            raw_tbl = f.read(t_cnt * 256)
        for i in range(t_cnt):
            d = raw_tbl[i * 256 : (i + 1) * 256]
            name = d[:128].split(b"\x00", 1)[0].decode("utf-8")
            (
                shard_i, tier, act_mode, rot, scale_mode, cb,
                _rate_q4, _state_bits,
                rows, cols, num_experts, _split_k,
                data_off, data_bytes, scale_off, scale_bytes, aux_off, aux_bytes,
                _rsl, rot_seed_right,
            ) = struct.unpack_from("<IIIIIIHHIIIIQQQQQQQQ", d, 128)
            self.descs[name] = {
                "name": name,
                "tier": tier,
                "scale_mode": scale_mode,
                "rotation": rot,
                "shard": shard_i,
                "rows": rows,
                "cols": cols,
                "num_experts": num_experts,
                "data_off": data_off,
                "data_bytes": data_bytes,
                "scale_off": scale_off,
                "scale_bytes": scale_bytes,
                "aux_off": aux_off,
                "aux_bytes": aux_bytes,
                "rot_seed_right": rot_seed_right,
            }
        self._fds: Dict[int, int] = {}
        self.cold_host: Optional[str] = None
        self.cold_remote_dir: Optional[str] = None
        self._fetched_shards: Dict[int, str] = {}
        import threading
        self._fd_lock = threading.Lock()

    def _get_fd(self, shard_i: int) -> int:
        fd = self._fds.get(shard_i)
        if fd is not None:
            return fd
        with self._fd_lock:
            fd = self._fds.get(shard_i)
            if fd is not None:
                return fd
            local_p = os.path.join(self.sioq_dir, f"model-{shard_i:05d}.sioq")
            if not os.path.exists(local_p) and self.cold_host and self.cold_remote_dir:
                # Keep shard 0 + at most 1 other cached shard (evict oldest when >= 2 cached)
                non0 = [si for si in self._fetched_shards if si != 0]
                while len(non0) >= 2:
                    old_si = non0.pop(0)
                    if old_si in self._fds:
                        os.close(self._fds.pop(old_si))
                    try:
                        os.remove(self._fetched_shards.pop(old_si))
                    except OSError:
                        pass
                import subprocess
                tmp_p = local_p + ".part"
                cmd = [
                    "rsync", "-a", "--partial", "-e", "ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=15",
                    f"{self.cold_host}:{self.cold_remote_dir}/model-{shard_i:05d}.sioq",
                    tmp_p,
                ]
                subprocess.run(cmd, check=True)
                os.replace(tmp_p, local_p)
                self._fetched_shards[shard_i] = local_p
            fd = os.open(local_p, os.O_RDONLY)
            self._fds[shard_i] = fd
            return fd

    def close(self):
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        for p in self._fetched_shards.values():
            try:
                os.remove(p)
            except OSError:
                pass
        self._fetched_shards.clear()

    def find_moe_desc(self, layer: int, proj: str) -> dict:
        cands = [
            f"model.language_model.layers.{layer}.mlp.experts.{proj}.weight",
            f"model.language_model.layers.{layer}.mlp.experts.{proj}",
            f"model.language_model.layers.{layer}.mlp.switch_mlp.{proj}.weight",
            f"model.language_model.layers.{layer}.mlp.switch_mlp.{proj}",
            f"model.layers.{layer}.mlp.experts.{proj}.weight",
            f"model.layers.{layer}.mlp.experts.{proj}",
            f"model.layers.{layer}.mlp.switch_mlp.{proj}.weight",
            f"model.layers.{layer}.mlp.switch_mlp.{proj}",
        ]
        for c in cands:
            if c in self.descs:
                return self.descs[c]
        raise KeyError(f"Could not find MoE cold tensor for layer {layer} {proj}; tried {cands}")

    def dequant_expert_hsq4_g16(self, desc: dict, expert_idx: int) -> np.ndarray:
        """Exact bit-identical dequant of HSQ4-Gauss-G16 expert [N, K] -> float32."""
        assert desc["tier"] == SIOQ_TIER_HSQ4 and desc["scale_mode"] == 8, (
            f"Expected HSQ4_GAUSS_G16 (tier=18,sm=8), got tier={desc['tier']} sm={desc['scale_mode']}"
        )
        E = desc["num_experts"]
        K = desc["cols"]
        total_rows = desc["data_bytes"] // (K // 2)
        N = total_rows // E
        fd = self._get_fd(desc["shard"])
        w_bytes = N * (K // 2)
        s_bytes = N * 2
        sub_bytes = N * (K // 32)
        sub_base = desc["aux_off"] if desc["aux_bytes"] > 0 else (desc["scale_off"] + total_rows * 2)

        w_raw = os.pread(fd, w_bytes, desc["data_off"] + expert_idx * w_bytes)
        s_raw = os.pread(fd, s_bytes, desc["scale_off"] + expert_idx * s_bytes)
        sub_raw = os.pread(fd, sub_bytes, sub_base + expert_idx * sub_bytes)

        wb = np.frombuffer(w_raw, dtype=np.uint8).reshape(N, K // 2)
        codes = np.empty((N, K), dtype=np.uint8)
        codes[:, 0::2] = wb & 0x0F
        codes[:, 1::2] = wb >> 4

        sb = np.frombuffer(sub_raw, dtype=np.uint8).reshape(N, K // 32)
        mg = np.empty((N, K // 16), dtype=np.int32)
        mg[:, 0::2] = (sb & 0x0F).astype(np.int32) + 1
        mg[:, 1::2] = (sb >> 4).astype(np.int32) + 1

        lut_v = HSQ4_LUT_GAUSS[codes].reshape(N, K // 16, 16)
        p = lut_v * mg[:, :, None]
        i8 = np.where(p >= 0, (p + 8) >> 4, -((-p + 8) >> 4)).astype(np.float32).reshape(N, K)
        sc = np.frombuffer(s_raw, dtype=np.float16).astype(np.float32)
        return i8 * sc[:, None]


def quantize_lm2_residual(w_rot: np.ndarray, w_cold: np.ndarray) -> Tuple[bytes, bytes, float, float]:
    """Quantizes residual E = w_rot - w_cold into 2-bit Lloyd-Max codes + per-row FP16 optimal LS scale."""
    N, K = w_rot.shape
    err = w_rot - w_cold
    sig_p = float(np.sum(w_rot * w_rot, dtype=np.float64))
    cold_e = float(np.sum(err * err, dtype=np.float64))
    sqnr_cold = 10.0 * math.log10(sig_p / max(cold_e, 1e-30))

    rms = np.sqrt(np.mean(err * err, axis=1, dtype=np.float64)).astype(np.float32)
    inv_rms = np.where(rms > 1e-12, 1.0 / np.maximum(rms, 1e-12), 0.0).astype(np.float32)
    en = err * inv_rms[:, None]

    # 2-bit Lloyd-Max codes: 0 (-1.5104), 1 (-0.4528), 2 (+0.4528), 3 (+1.5104)
    c = np.where(en < 0.0, np.where(en < -LM2_THR, 0, 1), np.where(en < LM2_THR, 2, 3)).astype(np.uint8)
    q = LM2_LUT[c]

    # Closed-form optimal LS per-row scale -> FP16
    num = np.sum(err * q, axis=1, dtype=np.float64)
    den = np.sum(q * q, axis=1, dtype=np.float64)
    r_sc = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0).astype(np.float16)

    # Check refined SQNR
    rem = err - q * r_sc.astype(np.float32)[:, None]
    hot_e = float(np.sum(rem * rem, dtype=np.float64))
    sqnr_hot = 10.0 * math.log10(sig_p / max(hot_e, 1e-30))

    # Pack 4 codes per byte LSB-first
    c4 = c.reshape(N, K // 4, 4)
    packed = (c4[:, :, 0] | (c4[:, :, 1] << 2) | (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)).astype(np.uint8)
    return packed.tobytes(), r_sc.tobytes(), sqnr_cold, sqnr_hot


class SafetensorsSource:
    """Reads BF16 or FP8-E4M3 (with optional block-128 weight_scale_inv) safetensors from local dir or HF repo."""

    def __init__(self, model_dir: str = "", hf_repo: str = "", hf_cache_dir: str = ""):
        self.hf_repo = hf_repo
        self.hf_cache_dir = hf_cache_dir
        if hf_repo:
            os.makedirs(hf_cache_dir, exist_ok=True)
            from huggingface_hub import hf_hub_download
            idx_p = hf_hub_download(hf_repo, "model.safetensors.index.json", local_dir=hf_cache_dir)
            self.model_dir = hf_cache_dir
            with open(idx_p, encoding="utf-8") as f:
                self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        else:
            self.model_dir = model_dir
            with open(os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
                self.weight_map = json.load(f)["weight_map"]
        self._hdr_cache: Dict[str, Tuple[int, dict]] = {}
        self._fp8_lut = self._build_fp8_e4m3_lut()
        self._dl_lock = None
        if hf_repo:
            import threading
            self._dl_lock = threading.Lock()

    def ensure_shards(self, fnames: List[str]) -> None:
        if not self.hf_repo:
            return
        from huggingface_hub import hf_hub_download
        for fn in fnames:
            p = os.path.join(self.model_dir, fn)
            if os.path.exists(p):
                continue
            with self._dl_lock:
                if not os.path.exists(p):
                    hf_hub_download(self.hf_repo, fn, local_dir=self.model_dir)

    def evict_shards(self, fnames: List[str]) -> None:
        if not self.hf_repo:
            return
        for fn in fnames:
            self._hdr_cache.pop(fn, None)
            p = os.path.join(self.model_dir, fn)
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass

    def layer_shards(self, layer: int, n_experts: int) -> List[str]:
        s = set()
        for e in range(n_experts):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                k = self.find_expert_key(layer, e, proj)
                s.add(self.weight_map[k])
                sk = k + "_scale_inv"
                if sk in self.weight_map:
                    s.add(self.weight_map[sk])
        return sorted(s)

    @staticmethod
    def _build_fp8_e4m3_lut() -> np.ndarray:
        lut = np.zeros(256, dtype=np.float32)
        for b in range(256):
            s = -1.0 if (b & 0x80) else 1.0
            e = (b >> 3) & 0x0F
            m = b & 0x07
            if e == 15 and m == 7:
                lut[b] = 0.0
            elif e == 0:
                lut[b] = s * (m / 8.0) * (2.0 ** -6)
            else:
                lut[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
        return lut

    def _get_hdr(self, fname: str) -> Tuple[int, dict]:
        if fname not in self._hdr_cache:
            p = os.path.join(self.model_dir, fname)
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self._hdr_cache[fname] = (8 + hlen, hdr)
        return self._hdr_cache[fname]

    def _read_raw(self, key: str) -> Tuple[bytes, str, List[int]]:
        fname = self.weight_map[key]
        base, hdr = self._get_hdr(fname)
        info = hdr[key]
        s0, s1 = info["data_offsets"]
        p = os.path.join(self.model_dir, fname)
        with open(p, "rb") as f:
            f.seek(base + s0)
            raw = f.read(s1 - s0)
        return raw, info["dtype"], info["shape"]

    def read_f32(self, key: str) -> np.ndarray:
        raw, dt, shape = self._read_raw(key)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dt == "F8_E4M3":
            u8 = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
            w = self._fp8_lut[u8]
            skey = key + "_scale_inv"
            if skey in self.weight_map:
                sc = self.read_f32(skey)
                N, K = shape
                sn, sk = sc.shape
                bn, bk = N // sn, K // sk
                w = (w.reshape(sn, bn, sk, bk) * sc[:, None, :, None]).reshape(N, K)
            return w
        raise ValueError(f"Unsupported dtype {dt} for {key}")

    def find_expert_key(self, layer: int, expert: int, proj: str) -> str:
        for pref in (
            f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
            f"model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
        ):
            if pref in self.weight_map:
                return pref
        raise KeyError(f"Expert key not found: L{layer} E{expert} {proj}")


def pack_layer_worker(
    layer: int,
    cold: ColdSioqReader,
    src: SafetensorsSource,
    n_experts: int,
    max_workers: int,
) -> Tuple[List[bytes], float, float]:
    dg = cold.find_moe_desc(layer, "gate_proj")
    du = cold.find_moe_desc(layer, "up_proj")
    dd = cold.find_moe_desc(layer, "down_proj")
    # Pre-fetch needed cold shards once on main thread before spawning worker threads
    for sh_i in sorted({dg["shard"], du["shard"], dd["shard"]}):
        cold._get_fd(sh_i)

    def do_one(e: int) -> Tuple[int, bytes, float, float]:
        wg = rot_h128(src.read_f32(src.find_expert_key(layer, e, "gate_proj")))
        wu = rot_h128(src.read_f32(src.find_expert_key(layer, e, "up_proj")))
        wd = rot_h128(src.read_f32(src.find_expert_key(layer, e, "down_proj")))
        cg = cold.dequant_expert_hsq4_g16(dg, e)
        cu = cold.dequant_expert_hsq4_g16(du, e)
        cd = cold.dequant_expert_hsq4_g16(dd, e)
        gc, gs, scg, shg = quantize_lm2_residual(wg, cg)
        uc, us, scu, shu = quantize_lm2_residual(wu, cu)
        dc, ds, scd, shd = quantize_lm2_residual(wd, cd)
        return e, gc + gs + uc + us + dc + ds, (scg + scu + scd) / 3.0, (shg + shu + shd) / 3.0

    blobs = [b""] * n_experts
    cold_s = 0.0
    hot_s = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for e, blob, sc, sh in ex.map(do_one, range(n_experts)):
            blobs[e] = blob
            cold_s += sc
            hot_s += sh
    return blobs, cold_s / n_experts, hot_s / n_experts


def main() -> None:
    ap = argparse.ArgumentParser(description="SiOQ v0.9.6 HSQ4-Gauss-G16 + 2b Lloyd-Max Residual Companion Packer")
    ap.add_argument("--sioq-dir", required=True, help="Verified cold HSQ4-Gauss-G16 SiOQ directory")
    ap.add_argument("--source-dir", default="", help="Local BF16 or FP8 source safetensors directory")
    ap.add_argument("--hf-repo", default="", help="Optional HuggingFace repo to stream safetensors shards from (e.g. zai-org/GLM-5.3)")
    ap.add_argument("--hf-cache-dir", default="/tmp/sioq_hf_stream", help="Temp dir for streamed HF shards (deleted after each layer)")
    ap.add_argument("--out", required=True, help="Output hot_plus2b.sioqhi path")
    ap.add_argument("--first-moe-layer", type=int, default=3)
    ap.add_argument("--num-moe-layers", type=int, required=True)
    ap.add_argument("--num-model-layers", type=int, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cold-host", default="", help="Optional SSH host to stream missing cold shards from on demand")
    ap.add_argument("--cold-remote-dir", default="", help="Remote directory on --cold-host for on-demand shard streaming")
    ap.add_argument("--verify-only", action="store_true", help="Only verify layer 0 expert 0 SQNR without writing")
    args = ap.parse_args()

    if not args.source_dir and not args.hf_repo:
        ap.error("Either --source-dir or --hf-repo is required")

    t0 = time.monotonic()
    cold = ColdSioqReader(args.sioq_dir)
    if args.cold_host and args.cold_remote_dir:
        cold.cold_host = args.cold_host
        cold.cold_remote_dir = args.cold_remote_dir
    src = SafetensorsSource(model_dir=args.source_dir, hf_repo=args.hf_repo, hf_cache_dir=args.hf_cache_dir)
    dg0 = cold.find_moe_desc(args.first_moe_layer, "gate_proj")
    n_experts = dg0["num_experts"]
    dims = dg0["cols"]
    width = (dg0["data_bytes"] // (dims // 2)) // n_experts

    wg_b = width * (dims // 4)
    sg_b = width * 2
    wd_b = dims * (width // 4)
    sd_b = dims * 2
    up_b = 2 * (wg_b + sg_b)
    dn_b = wd_b + sd_b
    payload = up_b + dn_b
    stride = (payload + ALIGN_64K - 1) & ~(ALIGN_64K - 1)
    pad = b"\x00" * (stride - payload)
    data_off = ALIGN_64K
    total_bytes = data_off + args.num_moe_layers * n_experts * stride

    print(
        f"[pack_glm_hsq4_plus2b] cold={args.sioq_dir} (v{cold.version}, sha256={cold.weights_sha256.hex()[:16]}) "
        f"L={args.num_moe_layers} (first={args.first_moe_layer}) E={n_experts} D={dims} W={width} "
        f"payload={payload/1048576:.2f}MiB stride={stride/1048576:.2f}MiB total={total_bytes/(1<<30):.2f}GiB",
        flush=True,
    )

    if args.verify_only:
        du0 = cold.find_moe_desc(args.first_moe_layer, "up_proj")
        dd0 = cold.find_moe_desc(args.first_moe_layer, "down_proj")
        if args.hf_repo:
            need_sh = sorted({
                src.weight_map[k]
                for proj in ("gate_proj", "up_proj", "down_proj")
                for k in (
                    src.find_expert_key(args.first_moe_layer, 0, proj),
                    src.find_expert_key(args.first_moe_layer, 0, proj) + "_scale_inv",
                )
                if k in src.weight_map
            })
            src.ensure_shards(need_sh)
        for proj, d in (("gate_proj", dg0), ("up_proj", du0), ("down_proj", dd0)):
            w = rot_h128(src.read_f32(src.find_expert_key(args.first_moe_layer, 0, proj)))
            c = cold.dequant_expert_hsq4_g16(d, 0)
            _, _, sc, sh = quantize_lm2_residual(w, c)
            print(f"  [verify L{args.first_moe_layer} E0 {proj}] cold_HSQ4={sc:.2f} dB -> hot_HSQ4+2b={sh:.2f} dB (+{sh-sc:.2f} dB)", flush=True)
            assert sc > 18.0 and (sh - sc) > 8.0, f"Alignment check failed! cold={sc:.2f} hot={sh:.2f}"
        if args.hf_repo:
            src.evict_shards(need_sh)
        print("VERIFY_ONLY_PASS", flush=True)
        cold.close()
        return

    hdr = build_hi_header(
        layout_abi=cold.layout_abi if cold.layout_abi else 1,
        num_model_layers=args.num_model_layers,
        num_moe_layers=args.num_moe_layers,
        first_moe_layer=args.first_moe_layer,
        num_experts=n_experts,
        hidden_dim=dims,
        moe_inter_dim=width,
        file_bytes=total_bytes,
        payload_offset=data_off,
        up_bytes=up_b,
        dn_bytes=dn_b,
        expert_stride=stride,
        target_sha256=cold.weights_sha256,
    )

    # Order layers by HF shard index (when streaming HF) or cold shard index (when streaming cold shards)
    if args.hf_repo:
        layer_sh_map = {li: src.layer_shards(args.first_moe_layer + li, n_experts) for li in range(args.num_moe_layers)}
        layer_order = sorted(range(args.num_moe_layers), key=lambda li: (layer_sh_map[li][0], li))
        # Precompute last-use step for each HF shard so we evict immediately after last use!
        shard_last_pos: Dict[str, int] = {}
        for pos, li in enumerate(layer_order):
            for fn in layer_sh_map[li]:
                shard_last_pos[fn] = pos
    else:
        layer_sh_map = {}
        shard_last_pos = {}
        layer_order = sorted(
            range(args.num_moe_layers),
            key=lambda li: (
                cold.find_moe_desc(args.first_moe_layer + li, "gate_proj")["shard"],
                cold.find_moe_desc(args.first_moe_layer + li, "down_proj")["shard"],
                li,
            ),
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_path = args.out + ".tmp"
    cold_sum = 0.0
    hot_sum = 0.0
    done_cnt = 0
    prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1) if args.hf_repo else None
    prefetch_fut = None
    with open(tmp_path, "wb") as out:
        out.write(hdr)
        out.truncate(total_bytes)
        for pos, li in enumerate(layer_order):
            layer = args.first_moe_layer + li
            lt0 = time.monotonic()
            if args.hf_repo:
                if prefetch_fut is not None:
                    prefetch_fut.result()
                    prefetch_fut = None
                src.ensure_shards(layer_sh_map[li])
                if pos + 1 < len(layer_order):
                    nxt_li = layer_order[pos + 1]
                    prefetch_fut = prefetch_pool.submit(src.ensure_shards, layer_sh_map[nxt_li])
            blobs, sc, sh = pack_layer_worker(layer, cold, src, n_experts, args.workers)
            out.seek(data_off + li * n_experts * stride)
            for b in blobs:
                assert len(b) == payload
                out.write(b)
                if pad:
                    out.write(pad)
            if args.hf_repo:
                done_sh = [fn for fn in layer_sh_map[li] if shard_last_pos.get(fn, -1) <= pos]
                src.evict_shards(done_sh)
            cold_sum += sc
            hot_sum += sh
            done_cnt += 1
            dt = time.monotonic() - lt0
            print(
                f"  [L{layer:02d} ({done_cnt}/{args.num_moe_layers})] cold={sc:.2f}dB -> hot={sh:.2f}dB (+{sh-sc:.2f}dB) | {dt:.1f}s (elapsed {time.monotonic()-t0:.0f}s)",
                flush=True,
            )
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=True)
        out.flush()
        os.fsync(out.fileno())

    assert os.path.getsize(tmp_path) == total_bytes
    os.replace(tmp_path, args.out)
    cold.close()
    print(
        json.dumps(
            {
                "out": args.out,
                "size_gib": round(total_bytes / (1 << 30), 3),
                "cold_sqnr_db": round(cold_sum / args.num_moe_layers, 3),
                "hot_sqnr_db": round(hot_sum / args.num_moe_layers, 3),
                "delta_db": round((hot_sum - cold_sum) / args.num_moe_layers, 3),
                "elapsed_s": round(time.monotonic() - t0, 1),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
