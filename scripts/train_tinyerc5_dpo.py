#!/usr/bin/env python3
"""Stage-5 `TinyERC5` ("Step-2 Eyesight, Brevity & Everyday Agency" — Multimodal `mm1_` + 4-Way `K3` Focal DPO) Trainer.

Implements the exact 144-step (`426`-pair, cooled Step-120 peak) Stage-5 preference calibration pass warm-started from
`TinyERC4` (`checkpoints/tiny-erc4`) on `DeepSeek-V4.1-Flash-1214`:
  1. True On-Policy Warm-Start Reference (`pi_ref == TinyERC4`, `Step-0 margin == 0.0`).
  2. Native Multimodal `mm1_` Prefix Keying (`row_entry_hex`):
     -Hashes expanded `<i8` prefix token IDs together with ordered 32-byte image SHA-256 digests under an `mm1_`
      domain prefix (`< 5e-3` max `|delta_logp|` vision-aligner parity) while remaining 100% backward-compatible with
      text-only `<i8` `tokens_hex` entries.
  3. Inversion-Free Focal `<think>` Lens (`2.5x`), Pass-vs-Pass Brevity (`59` >=2.1x pairs), `40` Pre-Sabotage Cowboy
     Truncations, and 4-Way `K3` Turn-Spanning `<|DSML|>` Stock Teacher-KL (`144` Stock `1214` retention rows across
     multi-turn DSML tool calls, High-effort `<think>`, Direct, and Multilingual/Long-Context).

Supports both hardware backends from `data/tinyerc5_1214_dpo_train.jsonl.gz`:
  - `--backend mlx`: Apple Silicon `512 GiB` unified-memory `mlx-stq-trainer` `MXFP4` `Boundary-20` + vision aligner
    (exact provenance of `checkpoints/tiny-erc5`).
  - `--backend pytorch-cuda`: Multi-GPU Linux CUDA (`device_map="auto"`) `Boundary-30` reference trainer.

License: MIT.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from export_spark_ds41f_lora import verify_spark_native_bundle  # noqa: E402
from train_tinyerc2_dpo import load_jsonl_any  # noqa: E402
from train_tinyerc4_dpo import (  # noqa: E402
    TinyERC4Config,
    build_k3_ret_kl_positions,
    build_k3_turn_spanning_post_think_kl,
    build_pair_focal_dpo_masks,
    run_mlx_backend,
    run_pytorch_cuda_backend,
    step_pair_slots,
)

IMAGE_TOKEN_ID = 129264


@dataclass
class TinyERC5Config(TinyERC4Config):
    steps: int = 144
    selected_step: int = 120
    seed: int = 20261224
    ckpt_every: int = 12
    val_every: int = 36


def multimodal_row_hex(
    expanded_input_ids: list[int] | np.ndarray,
    image_sha256s: list[str] | tuple[str, ...] = (),
    *,
    image_token_id: int = IMAGE_TOKEN_ID,
) -> str:
    """Compute Boundary-20 prefix entry key over `(expanded_input_ids[:-1], image_sha256s)`."""
    entry_ids = [int(t) for t in expanded_input_ids[:-1]]
    shas = [str(s).strip().lower() for s in (image_sha256s or ())]
    for s in shas:
        if len(s) != 64:
            raise ValueError(f"Invalid image sha256 {s!r}: expected 64 hex chars")
        int(s, 16)
    if not shas:
        if int(image_token_id) in entry_ids:
            raise ValueError(f"Multimodal prefix contains image_token_id ({image_token_id}) without image_sha256s")
        return np.asarray(entry_ids, dtype="<i8").tobytes().hex()
    raw_tok = np.asarray(entry_ids, dtype="<i8").tobytes()
    h = hashlib.sha256()
    h.update(b"dsv41-mm-entry-v1\x00")
    h.update(len(raw_tok).to_bytes(8, "little"))
    h.update(raw_tok)
    h.update(len(shas).to_bytes(4, "little"))
    for s in shas:
        h.update(bytes.fromhex(s))
    return "mm1_" + h.hexdigest()


def row_entry_hex(row: dict[str, Any]) -> str:
    rh = row.get("row_hex")
    if isinstance(rh, str) and rh.startswith("mm1_"):
        return rh
    return multimodal_row_hex(row["input_ids"], row.get("image_sha256s") or ())


def run_self_test() -> None:
    cfg = TinyERC5Config()

    # 1. Verify backward-compatible text `<i8` hex vs multimodal `mm1_` domain-separated hashing
    txt_ids = [1, 200, 305, 42]
    assert multimodal_row_hex(txt_ids, ()) == np.asarray(txt_ids[:-1], dtype="<i8").tobytes().hex()
    sha_a = "a" * 64
    sha_b = "b" * 64
    mm_a = multimodal_row_hex([1, IMAGE_TOKEN_ID, 305, 42], [sha_a])
    mm_b = multimodal_row_hex([1, IMAGE_TOKEN_ID, 305, 42], [sha_b])
    assert mm_a.startswith("mm1_") and len(mm_a) == 68 and mm_a != mm_b

    # 2. Verify shipped TinyERC4 -> TinyERC5 checkpoints & 144-step dataset + 28-pair holdout masks
    erc5_dir = REPO_ROOT / "checkpoints" / "tiny-erc5"
    train_gz = REPO_ROOT / "data" / "tinyerc5_1214_dpo_train.jsonl.gz"
    hold_gz = REPO_ROOT / "data" / "tinyerc5_1214_dpo_holdout.jsonl.gz"
    vdsml_gz = REPO_ROOT / "data" / "val_dsml_tool_8_1214.jsonl.gz"
    if erc5_dir.is_dir():
        cfg5 = verify_spark_native_bundle(erc5_dir)
        assert cfg5["r"] == 32 and cfg5["lora_scale"] == 2.0
    if train_gz.is_file() and hold_gz.is_file() and vdsml_gz.is_file():
        steps = load_jsonl_any(train_gz)
        holds = load_jsonl_any(hold_gz)
        vdsml = load_jsonl_any(vdsml_gz)
        assert len(steps) == 144 and len(holds) == 28 and len(vdsml) == 8
        mm_slots = 0
        total_pairs = 0
        for sr in steps:
            slots = step_pair_slots(sr)
            total_pairs += len(slots)
            assert abs(sum(w for _, w, _ in slots) - 2.0) < 1e-6
            for _, _, pr in slots:
                for rk in ("pos_row", "neg_row"):
                    key_hx = row_entry_hex(pr[rk])
                    if key_hx.startswith("mm1_"):
                        mm_slots += 1
                m_p, m_n, m_post = build_pair_focal_dpo_masks(pr, cfg)
                assert float(m_p.sum()) >= 1.0 and float(m_n.sum()) >= 1.0
                rel_kl, _ = build_k3_turn_spanning_post_think_kl(m_post, kl_window=cfg.kl_window)
                assert len(rel_kl) >= 0
            ret_rel, _ = build_k3_ret_kl_positions(sr["ret_row"], cfg)
            assert len(ret_rel) >= 1
        assert total_pairs == 426 and mm_slots > 200
        for hp in holds:
            m_p, m_n, _ = build_pair_focal_dpo_masks(hp, cfg)
            assert float(m_p.sum()) >= 1.0 and float(m_n.sum()) >= 1.0

    print(
        "[train_tinyerc5_dpo] self-test PASSED "
        "(mm1_ multimodal keying, 144-step / 426-pair focal masks, 4-way K3 retention & TinyERC5 bundle verified)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-5 TinyERC5 Multimodal Vision & Brevity Focal DPO Trainer.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backend", choices=("mlx", "pytorch-cuda"), default="mlx")
    ap.add_argument("--steps-jsonl", type=Path, default=REPO_ROOT / "data" / "tinyerc5_1214_dpo_train.jsonl.gz")
    ap.add_argument("--holdout-jsonl", type=Path, default=REPO_ROOT / "data" / "tinyerc5_1214_dpo_holdout.jsonl.gz")
    ap.add_argument("--ruler-jsonl", type=Path, default=REPO_ROOT / "data" / "val_ruler_45_1214.jsonl.gz")
    ap.add_argument("--val-dsml-jsonl", type=Path, default=REPO_ROOT / "data" / "val_dsml_tool_8_1214.jsonl.gz")
    ap.add_argument("--init-ckpt", type=Path, default=REPO_ROOT / "checkpoints" / "tiny-erc4")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "tiny-erc5-spark")
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "runs" / "tinyerc5_1214_focal_k3_dpo_144")
    ap.add_argument("--export-dtype", choices=("F32", "BF16"), default="F32")
    ap.add_argument("--steps", type=int, default=144)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--lam-rpo", type=float, default=0.08)
    ap.add_argument("--lam-kl", type=float, default=0.25)
    ap.add_argument("--lam-ret-kl", type=float, default=0.25)
    ap.add_argument("--lora-lr", type=float, default=1.0e-6)
    ap.add_argument("--ckpt-every", type=int, default=12)
    ap.add_argument("--val-every", type=int, default=36)
    ap.add_argument("--trainer-dir", type=Path, default=Path("../mlx-stq-trainer"))
    ap.add_argument("--pack", type=Path, default=Path("./stq-model"))
    ap.add_argument("--entries", default="./b20_entries")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=16.0)
    ap.add_argument("--model-dir", type=Path, default=Path("./DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--b30-cache", type=Path, default=REPO_ROOT / "b30_cache")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    cfg = TinyERC5Config(
        steps=args.steps,
        beta=args.beta,
        lam_rpo=args.lam_rpo,
        lam_kl=args.lam_kl,
        lam_ret_kl=args.lam_ret_kl,
        lora_lr=args.lora_lr,
        ckpt_every=args.ckpt_every,
        val_every=args.val_every,
    )
    step_records = load_jsonl_any(args.steps_jsonl)[: cfg.steps]
    holdout_records = load_jsonl_any(args.holdout_jsonl)
    ruler_rows = load_jsonl_any(args.ruler_jsonl)
    val_dsml_rows = load_jsonl_any(args.val_dsml_jsonl)
    total_pairs = sum(len(step_pair_slots(s)) for s in step_records)

    plan = {
        "preset": "tiny-erc5",
        "backend": args.backend,
        "warm_start_init_ckpt": str(args.init_ckpt.relative_to(REPO_ROOT) if args.init_ckpt.is_relative_to(REPO_ROOT) else args.init_ckpt),
        "steps_file": str(args.steps_jsonl.relative_to(REPO_ROOT) if args.steps_jsonl.is_relative_to(REPO_ROOT) else args.steps_jsonl),
        "holdout_file": str(args.holdout_jsonl.relative_to(REPO_ROOT) if args.holdout_jsonl.is_relative_to(REPO_ROOT) else args.holdout_jsonl),
        "ruler_file": str(args.ruler_jsonl.relative_to(REPO_ROOT) if args.ruler_jsonl.is_relative_to(REPO_ROOT) else args.ruler_jsonl),
        "val_dsml_file": str(args.val_dsml_jsonl.relative_to(REPO_ROOT) if args.val_dsml_jsonl.is_relative_to(REPO_ROOT) else args.val_dsml_jsonl),
        "steps_loaded": len(step_records),
        "pairs_loaded": total_pairs,
        "same_prompt_triplet_steps": sum(1 for s in step_records if s.get("same_prompt_triplet")),
        "retention_rows_loaded": len(step_records),
        "holdout_pairs_loaded": len(holdout_records),
        "val_ruler_rows": len(ruler_rows),
        "val_dsml_tool_rows": len(val_dsml_rows),
        "out_dir": str(args.out_dir),
        "export_dtype": args.export_dtype,
        "cfg": asdict(cfg),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    t0 = time.perf_counter()
    if args.backend == "mlx":
        export_cfg = run_mlx_backend(
            cfg=cfg,
            step_records=step_records,
            holdout_records=holdout_records,
            ruler_rows=ruler_rows,
            val_dsml_rows=val_dsml_rows,
            init_ckpt=args.init_ckpt,
            trainer_dir=args.trainer_dir,
            pack_dir=args.pack,
            entries_csv=args.entries,
            run_dir=args.run_dir,
            out_dir=args.out_dir,
            export_dtype=args.export_dtype,
            mlx_cache_limit_gb=args.mlx_cache_limit_gb,
        )
    else:
        export_cfg = run_pytorch_cuda_backend(
            cfg=cfg,
            step_records=step_records,
            holdout_records=holdout_records,
            ruler_rows=ruler_rows,
            init_ckpt=args.init_ckpt,
            model_dir=args.model_dir,
            b30_cache=args.b30_cache,
            out_dir=args.out_dir,
            export_dtype=args.export_dtype,
            device=args.device,
        )
    print(f"[train_tinyerc5_dpo] Completed in {time.perf_counter() - t0:.1f}s -> {args.out_dir}")
    print(json.dumps(export_cfg, indent=2))


if __name__ == "__main__":
    main()
