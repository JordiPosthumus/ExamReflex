#!/usr/bin/env python3
"""1-Command Single-Pass Late-Layer (`L30-37`, `r=32`, `17.39M` params) LoRA Trainer & Exporter.

Wraps `jasontitus/mlx-stq-trainer` (`tools/loop_sft_train.py` + `tools/loop_export_sushi.py`)
and `scripts/export_spark_ds41f_lora.py`:
  - Leaves 80% of the 40-layer 552B model (`L0-29` and `L38-39`) 100% frozen.
  - Adapts only 8 late synthesis/decision layers (`--core 30-35 --coda-lora-layers 2`) in pure
    single-pass mode (`--control`, zero recurrent looping, zero DPO, zero MTP drafter surgery).
  - Supports exact audited presets `--preset clean720-1214`, `--preset t360-1214`, and `--preset sc2-1017`.
  - Selects the best cooled checkpoint on `val_ruler_45`, exports `sushi-dsv41-loop-v1`, and when
    `--export-spark-native <dir>` is passed, directly emits `spark-ds41f`'s flat
    `adapter_model.safetensors` + `adapter_config.json`.

Usage:
  python3 scripts/train_exam_reflex_lora.py --self-test
  python3 scripts/train_exam_reflex_lora.py --preset clean720-1214 --dry-run \
    --trainer-dir ../mlx-stq-trainer --pack ./stq-model --entries ./b20_entries \
    --export-spark-native ./runs/tiny-erc1-clean720-native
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
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from export_spark_ds41f_lora import export_to_spark_ds41f, verify_spark_native_bundle  # noqa: E402

PRESETS: dict[str, dict[str, Any]] = {
    "clean720-1214": {
        "val_jsonl_gz": REPO_ROOT / "data" / "val_ruler_45_1214.jsonl.gz",
        "rows_jsonl_gz": REPO_ROOT / "data" / "clean720_1214_train.jsonl.gz",
        "run_name": "erc1_1214_clean720_unbraked_cosine_tiny",
        "export_name": "erc1-clean720-tiny",
        "core": "30-35",
        "coda_lora_layers": 2,
        "lora_rank": 32,
        "scale": 2.0,
        "lora_lr": 7.5e-6,
        "lr_schedule": "cosine",
        "wsd_warmup_steps": 0,
        "wsd_cooldown_steps": 0,
        "warmup_frac": 0.05,
        "min_lr_ratio": 0.10,
        "wd": 0.01,
        "steps": 240,
        "rows_per_step": 4,
        "rows_per_pass": 4,
        "pass_tokens": 32768,
        "ret_frac": 0.25,
        "deterministic_3sup_1ret": True,
        "indep_cursors": False,
        "tranche_sup_size": 180,
        "lam_kl": 0.25,
        "kl_window": 128,
        "ret_think_kl_window": 192,
        "ret_think_kl_weight": 0.50,
        "lam_stop": 0.0,
        "stop_ce_mask_below": 1,
        "ckpt_every": 30,
        "val_every": 60,
        "val_rows": 45,
        "probe_val_every": 30,
        "probe_val_rows": 15,
        "low_mem": False,
        "mlx_cache_limit_gb": 16,
        "skip_init_val": True,
        "no_power_check": True,
        "min_cooled_step": 180,
        "final_tie_tol": 0.00035,
        "seed": 20261217,
    },
    "t360-1214": {
        "val_jsonl_gz": REPO_ROOT / "data" / "val_ruler_45_1214.jsonl.gz",
        "rows_jsonl_gz": REPO_ROOT / "data" / "t360_1214_train.jsonl.gz",
        "run_name": "erc1_1214_wsd_cd_t360_tiny",
        "export_name": "erc1-t360-tiny",
        "core": "30-35",
        "coda_lora_layers": 2,
        "lora_rank": 32,
        "scale": 2.0,
        "lora_lr": 7.5e-6,
        "lr_schedule": "wsd",
        "wsd_warmup_steps": 12,
        "wsd_cooldown_steps": 12,
        "warmup_frac": 0.04,
        "min_lr_ratio": 0.10,
        "wd": 0.01,
        "steps": 132,
        "rows_per_step": 4,
        "rows_per_pass": 1,
        "pass_tokens": 4096,
        "ret_frac": 0.25,
        "deterministic_3sup_1ret": True,
        "indep_cursors": False,
        "tranche_sup_size": 180,
        "lam_kl": 0.25,
        "kl_window": 128,
        "ret_think_kl_window": 192,
        "ret_think_kl_weight": 0.50,
        "lam_stop": 0.0,
        "stop_ce_mask_below": 1,
        "ckpt_every": 6,
        "val_every": 6,
        "val_rows": 45,
        "probe_val_every": 0,
        "probe_val_rows": 8,
        "low_mem": True,
        "mlx_cache_limit_gb": 2,
        "skip_init_val": True,
        "no_power_check": True,
        "min_cooled_step": 120,
        "final_tie_tol": 0.0,
        "seed": 20261214,
    },
    "sc2-1017": {
        "val_jsonl_gz": None,
        "rows_jsonl_gz": REPO_ROOT / "data" / "sc2_pure_stock_train.jsonl.gz",
        "run_name": "exam_reflex_r32_l30_37_1pass",
        "export_name": "export_exam_reflex",
        "core": "30-35",
        "coda_lora_layers": 2,
        "lora_rank": 32,
        "scale": 2.0,
        "lora_lr": 7.5e-6,
        "lr_schedule": "cosine",
        "wsd_warmup_steps": 0,
        "wsd_cooldown_steps": 0,
        "warmup_frac": 0.08,
        "min_lr_ratio": 0.08,
        "wd": 0.01,
        "steps": 144,
        "rows_per_step": 4,
        "rows_per_pass": 2,
        "pass_tokens": 16384,
        "ret_frac": 0.25,
        "deterministic_3sup_1ret": False,
        "indep_cursors": True,
        "tranche_sup_size": 0,
        "lam_kl": 0.30,
        "kl_window": 128,
        "ret_think_kl_window": 0,
        "ret_think_kl_weight": 0.0,
        "lam_stop": 0.0,
        "stop_ce_mask_below": 15,
        "ckpt_every": 18,
        "val_every": 36,
        "val_rows": 48,
        "probe_val_every": 0,
        "probe_val_rows": 0,
        "low_mem": True,
        "mlx_cache_limit_gb": 12,
        "skip_init_val": False,
        "no_power_check": False,
        "min_cooled_step": 0,
        "final_tie_tol": 0.0,
        "seed": 20261211,
    },
}


def build_train_command(
    *,
    python_exe: str,
    trainer_dir: Path,
    pack_dir: Path,
    entries_csv: str,
    rows_jsonls: list[Path],
    run_out: Path,
    core: str = "30-35",
    coda_lora_layers: int = 2,
    lora_rank: int = 32,
    scale: float = 2.0,
    lora_lr: float = 7.5e-6,
    lr_schedule: str = "cosine",
    wsd_warmup_steps: int = 0,
    wsd_cooldown_steps: int = 0,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.10,
    wd: float = 0.01,
    lam_kl: float = 0.25,
    kl_window: int = 128,
    ret_think_kl_window: int = 192,
    ret_think_kl_weight: float = 0.50,
    lam_stop: float = 0.0,
    ret_frac: float = 0.25,
    deterministic_3sup_1ret: bool = True,
    indep_cursors: bool = False,
    tranche_sup_size: int = 180,
    stop_ce_mask_below: int = 1,
    steps: int = 240,
    rows_per_step: int = 4,
    rows_per_pass: int = 4,
    pass_tokens: int = 32768,
    ckpt_every: int = 30,
    val_every: int = 60,
    val_rows: int = 45,
    probe_val_every: int = 30,
    probe_val_rows: int = 15,
    low_mem: bool = False,
    mlx_cache_limit_gb: int = 16,
    skip_init_val: bool = True,
    no_power_check: bool = True,
    seed: int = 20261217,
) -> list[str]:
    cmd: list[str] = [
        python_exe,
        str(trainer_dir / "tools" / "loop_sft_train.py"),
        "--pack", str(pack_dir),
        "--entries", entries_csv,
    ]
    for rp in rows_jsonls:
        cmd.extend(["--rows", str(rp)])
    cmd.extend([
        "--out", str(run_out),
        "--control",
        "--core", core,
        "--coda-lora-layers", str(coda_lora_layers),
        "--max-train-passes", "2",
        "--lora-rank", str(lora_rank),
        "--entry-rank", "16",
        "--b-init-scale", "0.0",
        "--scale", f"{scale:.1f}",
        "--targets", "wq_a,wkv,wq_b,wo_b,w2",
        "--lr-schedule", lr_schedule,
    ])
    if lr_schedule == "wsd":
        cmd.extend([
            "--wsd-warmup-steps", str(wsd_warmup_steps),
            "--wsd-cooldown-steps", str(wsd_cooldown_steps),
        ])
    cmd.extend([
        "--rows-per-step", str(rows_per_step),
        "--rows-per-pass", str(rows_per_pass),
        "--pass-tokens", str(pass_tokens),
        "--lora-lr", f"{lora_lr:.2e}",
        "--lr", "0.0",
        "--gate-lr-mult", "0.0",
        "--gm-lr-mult", "0.0",
        "--warmup-frac", f"{warmup_frac:.2f}",
        "--min-lr-ratio", f"{min_lr_ratio:.2f}",
        "--wd", f"{wd:.2f}",
        "--ret-frac", f"{ret_frac:.2f}",
    ])
    if deterministic_3sup_1ret:
        cmd.append("--deterministic-3sup-1ret")
    if indep_cursors:
        cmd.append("--indep-cursors")
    if tranche_sup_size > 0:
        cmd.extend(["--tranche-sup-size", str(tranche_sup_size)])
    cmd.extend([
        "--lam-kl", f"{lam_kl:.2f}",
        "--kl-window", str(kl_window),
        "--ret-think-kl-window", str(ret_think_kl_window),
        "--ret-think-kl-weight", f"{ret_think_kl_weight:.2f}",
        "--lam-stop", f"{lam_stop:.2f}",
        "--stop-ce-mask-below", str(stop_ce_mask_below),
        "--steps", str(steps),
        "--until-step", str(steps),
        "--ckpt-every", str(ckpt_every),
        "--val-every", str(val_every),
        "--val-rows", str(val_rows),
    ])
    if probe_val_every > 0 and probe_val_rows > 0:
        cmd.extend([
            "--probe-val-every", str(probe_val_every),
            "--probe-val-rows", str(probe_val_rows),
        ])
    if low_mem:
        cmd.append("--low-mem")
    cmd.extend(["--mlx-cache-limit-gb", str(mlx_cache_limit_gb)])
    if no_power_check:
        cmd.append("--no-power-check")
    if skip_init_val:
        cmd.append("--skip-init-val")
    cmd.extend(["--seed", str(seed)])
    return cmd


def select_best_ckpt(
    run_out: Path,
    *,
    val_rows: int = 0,
    min_cooled_step: int = 0,
    final_step: int | None = None,
    final_tie_tol: float = 0.0,
) -> tuple[Path, float]:
    log_p = run_out / "log.jsonl"
    vals: dict[int, float] = {}
    for ln in log_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        ev = json.loads(ln)
        if ev.get("event") in ("val", "probe_val"):
            if val_rows > 0 and ev.get("event") == "probe_val" and int(ev.get("n_rows", 0)) < val_rows:
                continue
            nll = float(ev.get("nll_t1_control") or (ev.get("nll_by_T") or {}).get("1") or (ev.get("nll_by_T") or {}).get("2") or 999.0)
            step = int(ev["step"])
            if (run_out / "ckpt" / f"step-{step:06d}").is_dir():
                vals[step] = nll

    cands = [(st, nll) for st, nll in sorted(vals.items()) if st >= min_cooled_step]
    if not cands:
        cands = sorted(vals.items())
    if not cands:
        raise RuntimeError(f"No validated checkpoints found in {log_p}")

    best_step, best_nll = min(cands, key=lambda x: x[1])
    if final_step is not None and final_step in vals and (vals[final_step] - best_nll) <= final_tie_tol:
        best_step, best_nll = final_step, vals[final_step]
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


def build_preset_command(
    preset_name: str,
    *,
    python_exe: str,
    trainer_dir: Path,
    pack_dir: Path,
    entries_csv: str,
    rows_jsonls: list[Path],
    run_out: Path,
    steps_override: int | None = None,
    lora_lr_override: float | None = None,
    lam_kl_override: float | None = None,
) -> list[str]:
    p = PRESETS[preset_name]
    return build_train_command(
        python_exe=python_exe,
        trainer_dir=trainer_dir,
        pack_dir=pack_dir,
        entries_csv=entries_csv,
        rows_jsonls=rows_jsonls,
        run_out=run_out,
        core=p["core"],
        coda_lora_layers=p["coda_lora_layers"],
        lora_rank=p["lora_rank"],
        scale=p["scale"],
        lora_lr=p["lora_lr"] if lora_lr_override is None else lora_lr_override,
        lr_schedule=p["lr_schedule"],
        wsd_warmup_steps=p["wsd_warmup_steps"],
        wsd_cooldown_steps=p["wsd_cooldown_steps"],
        warmup_frac=p["warmup_frac"],
        min_lr_ratio=p["min_lr_ratio"],
        wd=p["wd"],
        lam_kl=p["lam_kl"] if lam_kl_override is None else lam_kl_override,
        kl_window=p["kl_window"],
        ret_think_kl_window=p["ret_think_kl_window"],
        ret_think_kl_weight=p["ret_think_kl_weight"],
        lam_stop=p["lam_stop"],
        ret_frac=p["ret_frac"],
        deterministic_3sup_1ret=p["deterministic_3sup_1ret"],
        indep_cursors=p["indep_cursors"],
        tranche_sup_size=p["tranche_sup_size"],
        stop_ce_mask_below=p["stop_ce_mask_below"],
        steps=p["steps"] if steps_override is None else steps_override,
        rows_per_step=p["rows_per_step"],
        rows_per_pass=p["rows_per_pass"],
        pass_tokens=p["pass_tokens"],
        ckpt_every=p["ckpt_every"],
        val_every=p["val_every"],
        val_rows=p["val_rows"],
        probe_val_every=p["probe_val_every"],
        probe_val_rows=p["probe_val_rows"],
        low_mem=p["low_mem"],
        mlx_cache_limit_gb=p["mlx_cache_limit_gb"],
        skip_init_val=p["skip_init_val"],
        no_power_check=p["no_power_check"],
        seed=p["seed"],
    )


def run_self_test() -> None:
    # 1. Verify clean720-1214 preset matches exact audited run.json hyperparameters
    cmd_c720 = build_preset_command(
        "clean720-1214",
        python_exe="python3",
        trainer_dir=Path("./mlx-stq-trainer"),
        pack_dir=Path("./stq-model"),
        entries_csv="./b20_entries",
        rows_jsonls=[Path("./val_ruler_45.jsonl"), Path("./clean720.jsonl")],
        run_out=Path("./runs/clean720"),
    )
    assert "--control" in cmd_c720
    assert "--deterministic-3sup-1ret" in cmd_c720
    assert cmd_c720[cmd_c720.index("--core") + 1] == "30-35"
    assert cmd_c720[cmd_c720.index("--coda-lora-layers") + 1] == "2"
    assert cmd_c720[cmd_c720.index("--lora-rank") + 1] == "32"
    assert cmd_c720[cmd_c720.index("--scale") + 1] == "2.0"
    assert cmd_c720[cmd_c720.index("--lr-schedule") + 1] == "cosine"
    assert cmd_c720[cmd_c720.index("--steps") + 1] == "240"
    assert cmd_c720[cmd_c720.index("--tranche-sup-size") + 1] == "180"
    assert cmd_c720[cmd_c720.index("--lam-kl") + 1] == "0.25"
    assert cmd_c720[cmd_c720.index("--ret-think-kl-window") + 1] == "192"
    assert cmd_c720[cmd_c720.index("--ret-think-kl-weight") + 1] == "0.50"
    assert cmd_c720[cmd_c720.index("--lam-stop") + 1] == "0.00"
    assert cmd_c720[cmd_c720.index("--stop-ce-mask-below") + 1] == "1"
    assert cmd_c720[cmd_c720.index("--seed") + 1] == "20261217"

    # 2. Verify t360-1214 preset matches exact WSD 132-step (12w + 108s + 12cd) settings
    cmd_t360 = build_preset_command(
        "t360-1214",
        python_exe="python3",
        trainer_dir=Path("./mlx-stq-trainer"),
        pack_dir=Path("./stq-model"),
        entries_csv="./b20_entries",
        rows_jsonls=[Path("./val_ruler_45.jsonl"), Path("./t360.jsonl")],
        run_out=Path("./runs/t360"),
    )
    assert cmd_t360[cmd_t360.index("--lr-schedule") + 1] == "wsd"
    assert cmd_t360[cmd_t360.index("--wsd-warmup-steps") + 1] == "12"
    assert cmd_t360[cmd_t360.index("--wsd-cooldown-steps") + 1] == "12"
    assert cmd_t360[cmd_t360.index("--steps") + 1] == "132"
    assert cmd_t360[cmd_t360.index("--seed") + 1] == "20261214"

    # 3. Verify all shipped checkpoint bundles (sushi split & spark-ds41f native)
    for split_ckpt in ("simple-candidate-1", "tiny-erc1"):
        verify_exported_bundle(REPO_ROOT / "checkpoints" / split_ckpt)
    for native_ckpt in ("tiny-erc1-clean720", "tiny-erc1-t360"):
        ck_p = REPO_ROOT / "checkpoints" / native_ckpt
        if ck_p.is_dir():
            verify_spark_native_bundle(ck_p)

    print(
        "[train_exam_reflex_lora] self-test PASSED "
        "(clean720-1214 & t360-1214 presets, CLI flags & all shipped checkpoints verified)."
    )


def _unpack_if_gz(path: Path, dst_dir: Path, dry_run: bool) -> Path:
    if not path.name.endswith(".gz"):
        return path
    unpacked = dst_dir / path.name[:-3]
    if dry_run:
        return unpacked
    dst_dir.mkdir(parents=True, exist_ok=True)
    unpacked.write_bytes(gzip.decompress(path.read_bytes()))
    return unpacked


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export the 17.39M single-pass L30-37 ExamReflex LoRA.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved loop_sft_train.py command and exit")
    ap.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="clean720-1214",
        help="Audited hyperparameter preset (default: clean720-1214)",
    )
    ap.add_argument("--trainer-dir", type=Path, default=Path("../mlx-stq-trainer"))
    ap.add_argument("--pack", type=Path, default=Path("./stq-model"))
    ap.add_argument("--entries", default="./b20_entries", help="Comma-separated Boundary-20 entry cache dirs")
    ap.add_argument("--val-rows-file", type=Path, default=None, help="Optional held-out validation JSONL(.gz)")
    ap.add_argument("--rows", type=Path, default=None, help="Override training JSONL(.gz) path")
    ap.add_argument("--run-out", type=Path, default=None)
    ap.add_argument("--export-out", type=Path, default=None, help="Output dir for split sushi-dsv41-loop-v1 export")
    ap.add_argument(
        "--export-spark-native",
        type=Path,
        default=None,
        help="Directly emit spark-ds41f flat adapter_model.safetensors + adapter_config.json into this directory",
    )
    ap.add_argument("--spark-dtype", choices=("F32", "BF16"), default="F32")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lora-lr", type=float, default=None)
    ap.add_argument("--lam-kl", type=float, default=None)
    ap.add_argument("--stem-cache-gb", type=int, default=None)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    p = PRESETS[args.preset]
    run_out = args.run_out or (REPO_ROOT / "runs" / p["run_name"])
    export_out = args.export_out or (REPO_ROOT / "runs" / p["export_name"])
    val_src = args.val_rows_file if args.val_rows_file is not None else p["val_jsonl_gz"]
    train_src = args.rows if args.rows is not None else p["rows_jsonl_gz"]

    rows_inputs: list[Path] = []
    if val_src is not None:
        rows_inputs.append(_unpack_if_gz(Path(val_src), run_out, args.dry_run))
    rows_inputs.append(_unpack_if_gz(Path(train_src), run_out, args.dry_run))

    venv_py = args.trainer_dir / ".venv" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable

    cmd = build_preset_command(
        args.preset,
        python_exe=py_exe,
        trainer_dir=args.trainer_dir,
        pack_dir=args.pack,
        entries_csv=args.entries,
        rows_jsonls=rows_inputs,
        run_out=run_out,
        steps_override=args.steps,
        lora_lr_override=args.lora_lr,
        lam_kl_override=args.lam_kl,
    )

    stem_cache_gb = args.stem_cache_gb if args.stem_cache_gb is not None else (0 if args.preset != "sc2-1017" else 76)
    if args.dry_run:
        env_prefix = f"EXL3_STEM_CACHE_GB={stem_cache_gb}"
        if args.preset == "clean720-1214":
            env_prefix += " EXL3_PIN_VAL_STEMS=1 EXL3_KEEP_ATTN_SIDE=1 EXL3_QMM_TOKEN_CHUNK=32768"
        print(env_prefix + " " + " \\\n  ".join(cmd))
        if args.export_spark_native is not None:
            print(
                f"# Post-train spark-ds41f native export -> {args.export_spark_native} "
                f"(adapter_model.safetensors + adapter_config.json)"
            )
        return

    env = os.environ.copy()
    env["EXL3_STEM_CACHE_GB"] = str(stem_cache_gb)
    if args.preset == "clean720-1214":
        env.setdefault("EXL3_PIN_VAL_STEMS", "1")
        env.setdefault("EXL3_KEEP_ATTN_SIDE", "1")
        env.setdefault("EXL3_QMM_BATCH_ROWS", "1")
        env.setdefault("EXL3_QMM_TOKEN_CHUNK", "32768")
        env.setdefault("EXL3_QUERY_CHUNK", "128")
        env.setdefault("EXL3_TOKEN_CHUNK", "8192")
        env.setdefault("EXL3_HEAD_CHUNK", "512")
        env.setdefault("EXL3_TRAIN_CACHE_GB", "1")
    subprocess.run(cmd, env=env, check=True)

    eff_steps = args.steps if args.steps is not None else int(p["steps"])
    best_ckpt, best_nll = select_best_ckpt(
        run_out,
        val_rows=int(p["val_rows"]),
        min_cooled_step=min(int(p["min_cooled_step"]), eff_steps),
        final_step=eff_steps,
        final_tie_tol=float(p["final_tie_tol"]),
    )
    if export_out.exists():
        shutil.rmtree(export_out)
    subprocess.run(
        [py_exe, str(args.trainer_dir / "tools" / "loop_export_sushi.py"), str(best_ckpt), "--out", str(export_out)],
        check=True,
    )
    for rel in ("entry.safetensors", "core/adapter.safetensors", "coda/adapter.safetensors"):
        strip_safetensors_metadata(export_out / rel)
    verify_exported_bundle(export_out)
    print(f"[train_exam_reflex_lora] Exported {best_ckpt.name} (val NLL={best_nll:.6f}) -> {export_out}")

    if args.export_spark_native is not None:
        if args.export_spark_native.exists():
            shutil.rmtree(args.export_spark_native)
        cfg_native = export_to_spark_ds41f(
            export_out,
            args.export_spark_native,
            dtype=args.spark_dtype,
            source_export=p["export_name"],
        )
        print(
            f"[train_exam_reflex_lora] Exported spark-ds41f native bundle -> {args.export_spark_native} "
            f"(sha256={cfg_native['adapter_sha256'][:16]})"
        )


if __name__ == "__main__":
    main()
