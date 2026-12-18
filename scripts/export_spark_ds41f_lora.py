#!/usr/bin/env python3
"""Export split `core/coda` MLX or PyTorch LoRA checkpoints to `spark-ds41f` native format.

Produces a clean, path-scrubbed flat LoRA bundle directly loadable by Christopher Owen's
`spark-ds41f` (`spark_ds41.model.lora.load_lora_bundle` / `1221` `"ultra"` & `candidate-85+`
native TileLang `"lora"` config block):
  - `adapter_model.safetensors`: 80 tensors across layers `30..37` (`0` `__metadata__` entries):
      * `blocks.{L}.attn.linears.wq_a.lora_{a,b}`           `(5120, r)` / `(r, 1280)`
      * `blocks.{L}.attn.linears.wkv.lora_{a,b}`            `(5120, r)` / `(r, 512)`
      * `blocks.{L}.attn.linears.wq_b.lora_{a,b}`           `(1280, r)` / `(r, 32768)`
      * `blocks.{L}.attn.linears.wo_b.lora_{a,b}`           `(8192, r)` / `(r, 5120)`
      * `blocks.{L}.ffn.shared_experts.w2.lora_{a,b}`       `(2304, r)` / `(r, 5120)`
  - `adapter_config.json`: rank, `lora_alpha`, `lora_scale`, `adapter_layers`, `target_modules`,
    and `adapter_sha256` with all local filesystem prefixes scrubbed.

Accepts:
  1. Split `sushi-dsv41-loop-v1` 1-pass directory (`loop.json` + `core/` + `coda/`).
  2. Flat `spark-ds41f` directory or `.safetensors` / `.pt` PyTorch LoRA weights (supporting both
     canonical `blocks.{L}...` `(in, r)/(r, out)` keys and PyTorch `nn.Linear`-style
     `layers.{L}.{wq_a,wkv,wq_b,wo_b,shexp_w2}.lora_{a,b}` `(r, in)/(out, r)` keys in `F32` or `BF16`).

Usage:
  python3 scripts/export_spark_ds41f_lora.py --self-test
  python3 scripts/export_spark_ds41f_lora.py checkpoints/tiny-erc1 runs/tiny-erc1-spark-native
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# Exact DeepSeek-V4.1-Flash Boundary-30..37 projection dimensions: (in_features, out_features)
DSV41_TARGET_SPECS: dict[str, tuple[int, int, str]] = {
    "wq_a": (5120, 1280, "attn.linears.wq_a"),
    "wkv": (5120, 512, "attn.linears.wkv"),
    "wq_b": (1280, 32768, "attn.linears.wq_b"),
    "wo_b": (8192, 5120, "attn.linears.wo_b"),
    "shexp_w2": (2304, 5120, "ffn.shared_experts.w2"),
}

TARGET_ALIASES: dict[str, str] = {
    "wq_a": "wq_a",
    "q_a_proj": "wq_a",
    "wkv": "wkv",
    "kv_a_proj_with_mqa": "wkv",
    "wq_b": "wq_b",
    "q_b_proj": "wq_b",
    "wo_b": "wo_b",
    "o_proj": "wo_b",
    "w2": "shexp_w2",
    "shexp_w2": "shexp_w2",
    "down_proj": "shexp_w2",
}

DEFAULT_LAYERS: tuple[int, ...] = (30, 31, 32, 33, 34, 35, 36, 37)

_DTYPE_BYTES: dict[str, int] = {"F32": 4, "BF16": 2, "F16": 2}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def canonical_spark_key(layer: int, target: str, part: str) -> str:
    canon_t = TARGET_ALIASES[target]
    _, _, subpath = DSV41_TARGET_SPECS[canon_t]
    if part not in ("a", "b"):
        raise ValueError(f"Expected LoRA part 'a' or 'b', got {part!r}")
    return f"blocks.{int(layer)}.{subpath}.lora_{part}"


def scrub_source_string(raw: str) -> str:
    """Strip any machine-local path prefix while keeping relative `runs/...` provenance."""
    s = str(raw or "").strip().replace("\\", "/")
    if not s:
        return "from-scratch"
    idx = s.find("runs/")
    if idx >= 0:
        return s[idx:]
    return Path(s).name


def _f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 raw uint16 bits (pure NumPy, zero torch dependency)."""
    u32 = np.ascontiguousarray(arr_f32, dtype="<f4").view("<u4")
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + rounding_bias)
    return (rounded >> 16).astype("<u2")


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr_u16, dtype="<u2").astype("<u4") << 16
    return u32.view("<f4")


def write_clean_safetensors(tensors_f32: dict[str, np.ndarray], out_path: Path, dtype: str = "F32") -> str:
    """Deterministic zero-metadata safetensors writer supporting `F32` and `BF16`."""
    dt = dtype.upper()
    if dt not in ("F32", "BF16"):
        raise ValueError(f"Unsupported export dtype {dtype!r}; expected 'F32' or 'BF16'")

    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors_f32):
        arr = np.ascontiguousarray(tensors_f32[key], dtype="<f4")
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in tensor {key}")
        raw = arr.tobytes() if dt == "F32" else _f32_to_bf16_u16(arr).tobytes()
        end = offset + len(raw)
        header[key] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)
    return sha256_file(out_path)


def read_safetensors_f32(st_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Pure-NumPy safetensors reader supporting `F32`, `BF16`, and `F16`."""
    raw = st_path.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr: dict[str, Any] = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    body = memoryview(raw)[8 + hdr_len :]
    tensors: dict[str, np.ndarray] = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        dt = info["dtype"]
        shape = tuple(int(x) for x in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        buf = body[start:end]
        if dt == "F32":
            arr = np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
        elif dt == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2").reshape(shape)
            arr = _bf16_u16_to_f32(u16)
        elif dt == "F16":
            arr = np.frombuffer(buf, dtype="<f2").reshape(shape).astype(np.float32)
        else:
            raise ValueError(f"{st_path}: unsupported tensor dtype {dt!r} for {k}")
        tensors[k] = arr
    return tensors, hdr


_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^blocks\.(\d+)\.attn\.linears\.(wq_a|wkv|wq_b|wo_b)\.lora_(a|b)(?:\.weight)?$"),
    re.compile(r"^blocks\.(\d+)\.ffn\.shared_experts\.(w2)\.lora_(a|b)(?:\.weight)?$"),
    re.compile(
        r"^(?:base_model\.model\.)?(?:model\.)?(?:layers|blocks)\.(\d+)\."
        r"(?:self_attn\.|mlp\.|attn\.|ffn\.)?"
        r"(wq_a|wkv|wq_b|wo_b|shexp_w2|w2|q_a_proj|kv_a_proj_with_mqa|q_b_proj|o_proj|down_proj)\."
        r"lora_(a|b|A|B)(?:\.default)?(?:\.weight)?$"
    ),
)


def parse_lora_key(raw_key: str) -> tuple[int, str, str]:
    for pat in _KEY_PATTERNS:
        m = pat.match(raw_key)
        if m:
            layer = int(m.group(1))
            target = TARGET_ALIASES[m.group(2)]
            part = m.group(3).lower()
            return layer, target, part
    raise KeyError(
        f"Unrecognized LoRA tensor key {raw_key!r}; expected blocks.{{L}}... or "
        f"layers.{{L}}.{{wq_a,wkv,wq_b,wo_b,shexp_w2}}.lora_{{a,b}}"
    )


def normalize_to_spark_tensors(
    raw_tensors: dict[str, np.ndarray],
    *,
    rank: int,
    expected_layers: Iterable[int] | None = None,
) -> tuple[dict[str, np.ndarray], list[int], list[str]]:
    """Normalize split MLX or PyTorch `(r, in)/(out, r)` LoRA tensors into `spark-ds41f` `(in, r)/(r, out)` layout."""
    out: dict[str, np.ndarray] = {}
    layers_seen: set[int] = set()
    targets_seen: set[str] = set()

    for raw_k, val in raw_tensors.items():
        layer, target, part = parse_lora_key(raw_k)
        d_in, d_out, _ = DSV41_TARGET_SPECS[target]
        arr = np.asarray(val, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"{raw_k}: expected 2D LoRA matrix, got shape {arr.shape}")
        if part == "a":
            if arr.shape == (d_in, rank):
                norm_arr = arr
            elif arr.shape == (rank, d_in):
                norm_arr = arr.T.copy()
            else:
                raise ValueError(f"{raw_k}: invalid lora_a shape {arr.shape}; expected ({d_in}, {rank}) or ({rank}, {d_in})")
        else:
            if arr.shape == (rank, d_out):
                norm_arr = arr
            elif arr.shape == (d_out, rank):
                norm_arr = arr.T.copy()
            else:
                raise ValueError(f"{raw_k}: invalid lora_b shape {arr.shape}; expected ({rank}, {d_out}) or ({d_out}, {rank})")

        canon_k = canonical_spark_key(layer, target, part)
        if canon_k in out:
            raise ValueError(f"Duplicate canonical LoRA tensor key {canon_k} (from {raw_k})")
        out[canon_k] = np.ascontiguousarray(norm_arr, dtype=np.float32)
        layers_seen.add(layer)
        targets_seen.add(target)

    layers = sorted(layers_seen)
    if expected_layers is not None and layers != sorted(int(x) for x in expected_layers):
        raise ValueError(f"Adapter layers mismatch: got {layers}, expected {sorted(int(x) for x in expected_layers)}")

    targets = sorted(targets_seen)
    for layer in layers:
        for target in targets:
            for part in ("a", "b"):
                ck = canonical_spark_key(layer, target, part)
                if ck not in out:
                    raise ValueError(f"Missing required tensor {ck}")
    return out, layers, targets


from collections.abc import Iterable  # noqa: E402


def verify_spark_native_bundle(bundle_dir: Path, *, expected_layers: Iterable[int] = DEFAULT_LAYERS) -> dict[str, Any]:
    """Audit `adapter_config.json` + `adapter_model.safetensors` for `spark-ds41f` compatibility & hygiene."""
    cfg_p = bundle_dir / "adapter_config.json"
    st_p = bundle_dir / "adapter_model.safetensors"
    if not cfg_p.is_file() or not st_p.is_file():
        raise FileNotFoundError(f"{bundle_dir}: requires both adapter_config.json and adapter_model.safetensors")

    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    actual_sha = sha256_file(st_p)
    if cfg.get("adapter_sha256") != actual_sha:
        raise ValueError(f"{st_p}: sha256 {actual_sha} != adapter_config.json {cfg.get('adapter_sha256')}")

    rank = int(cfg["r"])
    if int(cfg.get("rank", rank)) != rank:
        raise ValueError(f"{cfg_p}: r ({rank}) != rank ({cfg.get('rank')})")
    alpha = float(cfg["lora_alpha"])
    if abs(float(cfg.get("lora_scale", alpha / rank)) - (alpha / rank)) > 1e-6:
        raise ValueError(f"{cfg_p}: lora_scale {cfg.get('lora_scale')} != lora_alpha / r ({alpha / rank})")
    if cfg.get("fan_in_fan_out") is not False:
        raise ValueError(f"{cfg_p}: expected fan_in_fan_out == False")

    tensors, hdr = read_safetensors_f32(st_p)
    if hdr.get("__metadata__") is not None:
        raise ValueError(f"{st_p}: unexpected __metadata__ in safetensors header")

    dtypes = {hdr[k]["dtype"] for k in hdr if k != "__metadata__"}
    if not dtypes <= {"F32", "BF16"} or len(dtypes) != 1:
        raise ValueError(f"{st_p}: expected uniform F32 or BF16 tensors, got dtypes {sorted(dtypes)}")

    _, layers, targets = normalize_to_spark_tensors(tensors, rank=rank, expected_layers=expected_layers)
    if layers != [int(x) for x in cfg["adapter_layers"]]:
        raise ValueError(f"{cfg_p}: adapter_layers {cfg['adapter_layers']} != tensor layers {layers}")
    if targets != sorted(str(t) for t in cfg["target_modules"]):
        raise ValueError(f"{cfg_p}: target_modules {cfg['target_modules']} != tensor targets {targets}")
    return cfg


def export_to_spark_ds41f(
    src: Path,
    dst_dir: Path,
    *,
    rank: int | None = None,
    alpha: float | None = None,
    dtype: str = "F32",
    source_export: str | None = None,
    training_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert split `core/coda` MLX export or PyTorch LoRA weights into `spark-ds41f` flat bundle."""
    raw_tensors: dict[str, np.ndarray] = {}
    inferred_training: dict[str, Any] = {}

    if src.is_dir() and (src / "core" / "adapter.safetensors").is_file() and (src / "coda" / "adapter.safetensors").is_file():
        core_cfg = json.loads((src / "core" / "adapter_config.json").read_text(encoding="utf-8"))
        coda_cfg = json.loads((src / "coda" / "adapter_config.json").read_text(encoding="utf-8"))
        if (src / "loop.json").is_file():
            loop_cfg = json.loads((src / "loop.json").read_text(encoding="utf-8"))
            if not loop_cfg.get("control", False) and int(loop_cfg.get("max_passes", 1)) != 1:
                raise ValueError(f"{src}: expected single-pass control export, got loop.json={loop_cfg.get('control')}")
        r_core = int(core_cfg["rank"])
        if int(coda_cfg["rank"]) != r_core:
            raise ValueError(f"core rank {r_core} != coda rank {coda_cfg['rank']}")
        a_core = float(core_cfg["alpha"])
        if float(coda_cfg["alpha"]) != a_core:
            raise ValueError(f"core alpha {a_core} != coda alpha {coda_cfg['alpha']}")
        rank = r_core if rank is None else int(rank)
        alpha = a_core if alpha is None else float(alpha)
        core_t, _ = read_safetensors_f32(src / "core" / "adapter.safetensors")
        coda_t, _ = read_safetensors_f32(src / "coda" / "adapter.safetensors")
        overlap = set(core_t).intersection(coda_t)
        if overlap:
            raise ValueError(f"Overlapping core/coda keys: {sorted(overlap)[:5]}")
        raw_tensors.update(core_t)
        raw_tensors.update(coda_t)
        inferred_training = dict(core_cfg.get("training") or {})
        if source_export is None:
            source_export = src.name
    elif src.is_dir() and (src / "adapter_model.safetensors").is_file():
        in_cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
        rank = int(in_cfg.get("r") or in_cfg["rank"]) if rank is None else int(rank)
        alpha = float(in_cfg.get("lora_alpha") or in_cfg["alpha"]) if alpha is None else float(alpha)
        raw_tensors, _ = read_safetensors_f32(src / "adapter_model.safetensors")
        inferred_training = dict(in_cfg.get("training") or {})
        if source_export is None:
            source_export = str(in_cfg.get("source_export") or src.name)
    elif src.is_file() and src.suffix == ".safetensors":
        raw_tensors, _ = read_safetensors_f32(src)
        if rank is None:
            first_arr = next(iter(raw_tensors.values()))
            rank = int(min(first_arr.shape))
        if alpha is None:
            alpha = float(2.0 * rank)
        if source_export is None:
            source_export = src.stem
    elif src.is_file() and src.suffix in (".pt", ".pth", ".bin"):
        import torch  # local import so pure-NumPy workflows stay torch-free

        ckpt = torch.load(str(src), map_location="cpu", weights_only=True)
        state = ckpt.get("lora_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        for k, v in state.items():
            raw_tensors[str(k)] = v.detach().to(torch.float32).cpu().numpy()
        if isinstance(ckpt, dict):
            if rank is None and "rank" in ckpt:
                rank = int(ckpt["rank"])
            if alpha is None and "lora_alpha" in ckpt:
                alpha = float(ckpt["lora_alpha"])
            inferred_training = dict(ckpt.get("training") or {})
        if rank is None:
            first_arr = next(iter(raw_tensors.values()))
            rank = int(min(first_arr.shape))
        if alpha is None:
            alpha = float(2.0 * rank)
        if source_export is None:
            source_export = src.stem
    else:
        raise FileNotFoundError(f"Unsupported LoRA source {src}")

    assert rank is not None and alpha is not None
    spark_tensors, layers, targets = normalize_to_spark_tensors(raw_tensors, rank=rank)

    dst_dir.mkdir(parents=True, exist_ok=True)
    st_out = dst_dir / "adapter_model.safetensors"
    # Use safetensors.numpy when exporting standard F32 so key order & header bytes match export_to_c85_native_lora.py
    if dtype.upper() == "F32":
        try:
            from safetensors.numpy import save_file

            save_file(spark_tensors, str(st_out))
            digest = sha256_file(st_out)
        except Exception:
            digest = write_clean_safetensors(spark_tensors, st_out, dtype="F32")
    else:
        digest = write_clean_safetensors(spark_tensors, st_out, dtype=dtype.upper())

    clean_training = dict(training_meta if training_meta is not None else inferred_training)
    if "source" in clean_training:
        clean_training["source"] = scrub_source_string(str(clean_training["source"]))

    out_cfg: dict[str, Any] = {
        "r": int(rank),
        "rank": int(rank),
        "lora_alpha": float(alpha),
        "lora_scale": float(alpha) / float(rank),
        "fan_in_fan_out": False,
        "adapter_layers": layers,
        "target_modules": targets,
        "adapter_sha256": digest,
        "source_export": scrub_source_string(source_export or "exam-reflex-lora"),
        "training": clean_training,
    }
    (dst_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    verify_spark_native_bundle(dst_dir, expected_layers=layers)
    return out_cfg


def run_self_test() -> None:
    rng = np.random.default_rng(20261218)
    r = 32
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        # 1. Test converting shipped split core/coda checkpoint `checkpoints/tiny-erc1` -> F32 spark-ds41f bundle
        tiny_src = REPO_ROOT / "checkpoints" / "tiny-erc1"
        if tiny_src.is_dir():
            out_mlx = tmp_p / "from_mlx_split"
            cfg_mlx = export_to_spark_ds41f(tiny_src, out_mlx, dtype="F32")
            assert cfg_mlx["adapter_layers"] == list(DEFAULT_LAYERS)
            assert cfg_mlx["target_modules"] == ["shexp_w2", "wkv", "wo_b", "wq_a", "wq_b"]
            assert cfg_mlx["r"] == 32 and cfg_mlx["lora_alpha"] == 64.0 and cfg_mlx["lora_scale"] == 2.0

        # 2. Test converting PyTorch `(r, in)` / `(out, r)` `layers.{30..37}.{target}.lora_{a,b}` -> BF16 spark-ds41f bundle
        pt_style: dict[str, np.ndarray] = {}
        for layer in DEFAULT_LAYERS:
            for target, (d_in, d_out, _) in DSV41_TARGET_SPECS.items():
                pt_style[f"layers.{layer}.{target}.lora_a"] = rng.standard_normal((r, d_in), dtype=np.float32) * 0.01
                pt_style[f"layers.{layer}.{target}.lora_b"] = rng.standard_normal((d_out, r), dtype=np.float32) * 0.01

        pt_in = tmp_p / "pt_raw.safetensors"
        write_clean_safetensors(pt_style, pt_in, dtype="BF16")

        out_pt = tmp_p / "from_pytorch_bf16"
        cfg_pt = export_to_spark_ds41f(
            pt_in,
            out_pt,
            rank=r,
            alpha=64.0,
            dtype="BF16",
            source_export="pytorch-b30-self-test",
            training_meta={"source": "runs/self_test/step-000240", "step": 240, "zeroed": False},
        )
        loaded_t, loaded_hdr = read_safetensors_f32(out_pt / "adapter_model.safetensors")
        assert len(loaded_t) == 80
        assert loaded_hdr["blocks.30.attn.linears.wq_a.lora_a"]["dtype"] == "BF16"
        assert loaded_t["blocks.30.attn.linears.wq_a.lora_a"].shape == (5120, 32)
        assert loaded_t["blocks.30.attn.linears.wq_a.lora_b"].shape == (32, 1280)
        assert loaded_t["blocks.37.ffn.shared_experts.w2.lora_a"].shape == (2304, 32)
        assert loaded_t["blocks.37.ffn.shared_experts.w2.lora_b"].shape == (32, 5120)
        assert cfg_pt["adapter_sha256"] == sha256_file(out_pt / "adapter_model.safetensors")

        # 3. Verify shipped native spark-ds41f checkpoints if staged
        for ckpt_sub in ("tiny-erc1-clean720", "tiny-erc1-t360"):
            ck_p = REPO_ROOT / "checkpoints" / ckpt_sub
            if ck_p.is_dir():
                verify_spark_native_bundle(ck_p)

    print(
        "[export_spark_ds41f_lora] self-test PASSED "
        "(split core/coda & PyTorch (r,in)/(out,r) BF16/F32 -> 80-tensor spark-ds41f bundle verified)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Export MLX core/coda or PyTorch LoRA weights to spark-ds41f format.")
    ap.add_argument("src", nargs="?", type=Path, help="Input split MLX dir, flat bundle dir, or .safetensors/.pt file")
    ap.add_argument("dst", nargs="?", type=Path, help="Output spark-ds41f LoRA bundle directory")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit & bundle verification tests")
    ap.add_argument("--verify", type=Path, help="Verify an existing spark-ds41f native bundle directory and exit")
    ap.add_argument("--dtype", choices=("F32", "BF16", "f32", "bf16"), default="F32")
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--source-export", default=None)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.verify is not None:
        cfg = verify_spark_native_bundle(args.verify)
        print(json.dumps(cfg, indent=2))
        return
    if args.src is None or args.dst is None:
        ap.error("Provide <src> <dst>, --verify <dir>, or --self-test.")

    cfg = export_to_spark_ds41f(
        args.src,
        args.dst,
        rank=args.rank,
        alpha=args.alpha,
        dtype=args.dtype.upper(),
        source_export=args.source_export,
    )
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
