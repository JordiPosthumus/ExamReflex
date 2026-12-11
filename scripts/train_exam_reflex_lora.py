#!/usr/bin/env python3
"""1-Command Single-Pass Late-Layer (`L30-37`, `r=32`, `17.39M` params) LoRA Trainer & Exporter.

Wraps `jasontitus/mlx-stq-trainer` (`tools/loop_sft_train.py` + `tools/loop_export_sushi.py`,
with PR #11 `StemHostCache` `--control` & multi-turn `--stop-ce-mask-below` renormalization):
  - Leaves 80% of the 40-layer 552B model (`L0-29` and `L38-39`) 100% frozen.
  - Adapts only 8 late synthesis/decision layers (`--core 30-35 --coda-lora-layers 2`) in pure
    single-pass mode (`--control`, zero recurrent looping, zero DPO, zero MTP drafter surgery).
  - Selects the checkpoint with lowest held-out validation NLL, exports `sushi-dsv41-loop-v1`,
    strips safetensors `__metadata__`, and verifies `control == True` & `zero_gates == True`.

Usage:
  python3 scripts/train_exam_reflex_lora.py --self-test
  python3 scripts/train_exam_reflex_lora.py --dry-run --trainer-dir ../mlx-stq-trainer --pack ./stq-model --entries ./b20_entries
  python3 scripts/train_exam_reflex_lora.py --trainer-dir ../mlx-stq-trainer --pack ./stq-model --entries ./b20_entries
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROWS_GZ = REPO_ROOT / "data" / "sc2_pure_stock_train.jsonl.gz"


def build_train_command(
    *,
    python_exe: str,
    trainer_dir: Path,
    pack_dir: Path,
    entries_csv: str,
    rows_jsonl: Path,
    run_out: Path,
    core: str = "30-35",
    coda_lora_layers: int = 2,
    lora_rank: int = 32,
    scale: float = 2.0,
    lora_lr: float = 7.5e-6,
    lam_kl: float = 0.30,
    ret_frac: float = 0.25,
    stop_ce_mask_below: int = 15,
    steps: int = 144,
    val_rows: int = 48,
    seed: int = 20261211,
) -> list[str]:
    return [
        python_exe,
        str(trainer_dir / "tools" / "loop_sft_train.py"),
        "--pack", str(pack_dir),
        "--entries", entries_csv,
        "--rows", str(rows_jsonl),
        "--out", str(run_out),
        "--control",
        "--core", core,
        "--coda-lora-layers", str(coda_lora_layers),
        "--max-train-passes", "2",
        "--lora-rank", str(lora_rank),
        "--entry-rank", "16",
        "--scale", f"{scale:.1f}",
        "--targets", "wq_a,wkv,wq_b,wo_b,w2",
        "--rows-per-step", "4",
        "--rows-per-pass", "2",
        "--pass-tokens", "16384",
        "--lora-lr", f"{lora_lr:.2e}",
        "--lr", "0.0",
        "--gate-lr-mult", "0.0",
        "--gm-lr-mult", "0.0",
        "--warmup-frac", "0.08",
        "--min-lr-ratio", "0.08",
        "--wd", "0.01",
        "--ret-frac", f"{ret_frac:.2f}",
        "--lam-kl", f"{lam_kl:.2f}",
        "--kl-window", "128",
        "--stop-ce-mask-below", str(stop_ce_mask_below),
        "--steps", str(steps),
        "--ckpt-every", "18",
        "--val-every", "36",
        "--val-rows", str(val_rows),
        "--indep-cursors",
        "--low-mem",
        "--mlx-cache-limit-gb", "12",
        "--seed", str(seed),
    ]


def select_best_ckpt(run_out: Path) -> tuple[Path, float]:
    log_p = run_out / "log.jsonl"
    best_step: int | None = None
    best_nll = float("inf")
    for ln in log_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        ev = json.loads(ln)
        if ev.get("event") in ("val", "probe_val"):
            nll = float(ev.get("nll_t1_control") or (ev.get("nll_by_T") or {}).get("2") or 999.0)
            step = int(ev["step"])
            ckpt = run_out / "ckpt" / f"step-{step:06d}"
            if ckpt.is_dir() and nll < best_nll:
                best_nll = nll
                best_step = step
    if best_step is None:
        raise RuntimeError(f"No validated checkpoints found in {log_p}")
    return run_out / "ckpt" / f"step-{best_step:06d}", best_nll


def strip_safetensors_metadata(st_path: Path) -> None:
    raw = st_path.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr: dict[str, Any] = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    if "__metadata__" in hdr:
        del hdr["__metadata__"]
        new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(new_hdr) % 8)) % 8
        new_hdr += b" " * pad
        st_path.write_bytes(struct.pack("<Q", len(new_hdr)) + new_hdr + raw[8 + hdr_len :])


def verify_exported_bundle(export_dir: Path) -> None:
    meta = json.loads((export_dir / "loop.json").read_text(encoding="utf-8"))
    assert meta.get("format") == "sushi-dsv41-loop-v1", f"Unexpected format: {meta.get('format')}"
    assert meta.get("control") is True, f"Expected control=True, got {meta.get('control')}"
    assert all(meta.get("zero_gates", {}).values()), f"Expected zero_gates=True, got {meta.get('zero_gates')}"
    assert meta.get("adapters", {}).get("core", {}).get("layers") == [30, 31, 32, 33, 34, 35], meta
    assert meta.get("adapters", {}).get("coda", {}).get("layers") == [36, 37], meta
    for rel in ("entry.safetensors", "core/adapter.safetensors", "coda/adapter.safetensors"):
        p = export_dir / rel
        assert p.is_file(), f"Missing {p}"
        raw = p.read_bytes()
        hdr_len = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
        assert hdr.get("__metadata__") is None, f"Metadata leak in {p}"


def run_self_test() -> None:
    cmd = build_train_command(
        python_exe="python3",
        trainer_dir=Path("./mlx-stq-trainer"),
        pack_dir=Path("./stq-model"),
        entries_csv="./b20_entries",
        rows_jsonl=Path("./rows.clean.jsonl"),
        run_out=Path("./runs/test_sc"),
    )
    assert "--control" in cmd
    assert cmd[cmd.index("--core") + 1] == "30-35"
    assert cmd[cmd.index("--coda-lora-layers") + 1] == "2"
    assert cmd[cmd.index("--lora-rank") + 1] == "32"
    assert cmd[cmd.index("--stop-ce-mask-below") + 1] == "15"
    verify_exported_bundle(REPO_ROOT / "checkpoints" / "simple-candidate-1")
    print("[train_exam_reflex_lora] self-test PASSED (CLI flags & checkpoints/simple-candidate-1 bundle verified).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export the 17.39M single-pass L30-37 ExamReflex LoRA.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved loop_sft_train.py command and exit")
    ap.add_argument("--trainer-dir", type=Path, default=Path("../mlx-stq-trainer"))
    ap.add_argument("--pack", type=Path, default=Path("./stq-model"))
    ap.add_argument("--entries", default="./b20_entries", help="Comma-separated Boundary-20 entry cache dirs")
    ap.add_argument("--rows", type=Path, default=DEFAULT_ROWS_GZ)
    ap.add_argument("--run-out", type=Path, default=REPO_ROOT / "runs" / "exam_reflex_r32_l30_37_1pass")
    ap.add_argument("--export-out", type=Path, default=REPO_ROOT / "runs" / "export_exam_reflex")
    ap.add_argument("--steps", type=int, default=144)
    ap.add_argument("--lora-lr", type=float, default=7.5e-6)
    ap.add_argument("--lam-kl", type=float, default=0.30)
    ap.add_argument("--stem-cache-gb", type=int, default=76)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    rows_path = args.rows
    if rows_path.name.endswith(".gz") and not args.dry_run:
        args.run_out.mkdir(parents=True, exist_ok=True)
        unpacked = args.run_out / "rows.clean.jsonl"
        unpacked.write_bytes(gzip.decompress(rows_path.read_bytes()))
        rows_path = unpacked

    venv_py = args.trainer_dir / ".venv" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable

    cmd = build_train_command(
        python_exe=py_exe,
        trainer_dir=args.trainer_dir,
        pack_dir=args.pack,
        entries_csv=args.entries,
        rows_jsonl=rows_path,
        run_out=args.run_out,
        steps=args.steps,
        lora_lr=args.lora_lr,
        lam_kl=args.lam_kl,
    )
    if args.dry_run:
        print(f"EXL3_STEM_CACHE_GB={args.stem_cache_gb} " + " \\\n  ".join(cmd))
        return

    env = os.environ.copy()
    env["EXL3_STEM_CACHE_GB"] = str(args.stem_cache_gb)
    subprocess.run(cmd, env=env, check=True)

    best_ckpt, best_nll = select_best_ckpt(args.run_out)
    if args.export_out.exists():
        shutil.rmtree(args.export_out)
    subprocess.run(
        [py_exe, str(args.trainer_dir / "tools" / "loop_export_sushi.py"), str(best_ckpt), "--out", str(args.export_out)],
        check=True,
    )
    for rel in ("entry.safetensors", "core/adapter.safetensors", "coda/adapter.safetensors"):
        strip_safetensors_metadata(args.export_out / rel)
    verify_exported_bundle(args.export_out)
    print(f"[train_exam_reflex_lora] Exported {best_ckpt.name} (val NLL={best_nll:.6f}) -> {args.export_out}")


if __name__ == "__main__":
    main()
