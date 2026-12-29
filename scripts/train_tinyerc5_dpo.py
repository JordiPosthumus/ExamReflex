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
import base64
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from export_spark_ds41f_lora import verify_spark_native_bundle  # noqa: E402
from train_exam_reflex_pytorch import (  # noqa: E402
    load_mm1_images_archive,
    plan_dsv41_image_grid,
    row_hex_key as pytorch_text_row_hex_key,
)
from train_tinyerc2_dpo import load_jsonl_any  # noqa: E402
from train_tinyerc4_dpo import (  # noqa: E402
    TinyERC4Config,
    build_pair_focal_dpo_masks,
    build_pytorch_dpo_kl_plan,
    resolve_selected_step,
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


def pytorch_b30_row_key(row: dict[str, Any]) -> str:
    """Preserve domain-separated `mm1_` keys for multimodal rows while hashing text rows to 40-char sha256."""
    rh = row_entry_hex(row)
    if rh.startswith("mm1_"):
        return rh
    return pytorch_text_row_hex_key(row["input_ids"])


def export_rehydrated_mm1_rows_jsonl(
    step_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]],
    mm_images_tar: Path,
    out_jsonl: Path,
) -> int:
    """Write deduplicated multimodal `mm1_` rows with `_image_data_urls` hydrated for MLX `mxfp4_b20_produce.py --rows-jsonl`."""
    images_map = load_mm1_images_archive(mm_images_tar)
    seen: dict[str, dict[str, Any]] = {}
    for sr in step_records:
        for _, _, pr in step_pair_slots(sr):
            for rk in ("pos_row", "neg_row"):
                r = pr[rk]
                if r.get("image_sha256s"):
                    seen.setdefault(row_entry_hex(r), r)
    for hp in holdout_records:
        for rk in ("pos_row", "neg_row"):
            r = hp[rk]
            if r.get("image_sha256s"):
                seen.setdefault(row_entry_hex(r), r)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for hx in sorted(seen):
            row = dict(seen[hx])
            row["row_hex"] = hx
            row["_image_data_urls"] = [
                "data:image/png;base64," + base64.b64encode(images_map[sh]).decode("ascii")
                for sh in (row.get("image_sha256s") or ())
            ]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(seen)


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
    assert pytorch_b30_row_key({"input_ids": [1, IMAGE_TOKEN_ID, 305, 42], "image_sha256s": [sha_a]}) == mm_a
    assert pytorch_b30_row_key({"input_ids": [1, IMAGE_TOKEN_ID, 305, 42], "image_sha256s": [sha_b]}) == mm_b
    assert pytorch_b30_row_key({"input_ids": txt_ids}) == pytorch_text_row_hex_key(txt_ids)
    assert len(pytorch_b30_row_key({"input_ids": txt_ids})) == 40
    assert resolve_selected_step(TinyERC5Config()) == 120
    assert resolve_selected_step(TinyERC5Config(steps=24)) == 24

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
        kl_by_key = build_pytorch_dpo_kl_plan(steps, cfg, row_key_fn=pytorch_b30_row_key)
        mm_slots = 0
        total_pairs = 0
        mm_train_keys: set[str] = set()
        for sr in steps:
            slots = step_pair_slots(sr)
            total_pairs += len(slots)
            assert abs(sum(w for _, w, _ in slots) - 2.0) < 1e-6
            for _, _, pr in slots:
                for rk in ("pos_row", "neg_row"):
                    key_hx = row_entry_hex(pr[rk])
                    if key_hx.startswith("mm1_"):
                        mm_slots += 1
                        mm_train_keys.add(pytorch_b30_row_key(pr[rk]))
                assert float(pr["m_dpo_pos"].sum()) >= 1.0 and float(pr["m_dpo_neg"].sum()) >= 1.0
                pos_key = pytorch_b30_row_key(pr["pos_row"])
                assert np.all(np.isin(pr["rel_kl_pos"], kl_by_key[pos_key]))
                if len(pr["rel_kl_pos"]) > 0:
                    assert abs(float(pr["pos_w_kl"].sum()) - 1.0) < 1e-5
            ret_key = pytorch_b30_row_key(sr["ret_row"])
            assert len(sr["ret_rel"]) >= 1
            assert np.all(np.isin(sr["ret_rel"], kl_by_key[ret_key]))
        assert total_pairs == 426 and mm_slots > 200
        mm_hold_keys: set[str] = set()
        for hp in holds:
            for rk in ("pos_row", "neg_row"):
                key_hx = pytorch_b30_row_key(hp[rk])
                if key_hx.startswith("mm1_"):
                    mm_hold_keys.add(key_hx)
            m_p, m_n, _ = build_pair_focal_dpo_masks(hp, cfg)
            assert float(m_p.sum()) >= 1.0 and float(m_n.sum()) >= 1.0
        assert len(mm_train_keys) == 207 and len(mm_train_keys | mm_hold_keys) == 226
        mm_tar_gz = REPO_ROOT / "data" / "tinyerc5_1214_mm1_images.tar.gz"
        if mm_tar_gz.is_file():
            import struct
            mm_imgs = load_mm1_images_archive(mm_tar_gz)
            assert len(mm_imgs) == 790
            for sr in steps:
                for _, _, pr in step_pair_slots(sr):
                    for rk in ("pos_row", "neg_row"):
                        r = pr[rk]
                        for sh, (st, en) in zip(r.get("image_sha256s") or (), r.get("image_spans") or ()):
                            raw_png = mm_imgs[sh]
                            w, h = struct.unpack(">II", raw_png[16:24])
                            lh, lw, _, _ = plan_dsv41_image_grid(w, h)
                            assert (en - st) == (lh * (lw + 1) + 2)

    # Optional synthetic PyTorch autograd check for multimodal mm1_ keying + K3 KL
    try:
        import train_exam_reflex_pytorch as PT
        torch, _, F, _, sparse_topk_teacher_kl, _ = PT._build_pytorch_components()
        has_torch = True
    except ImportError:
        has_torch = False
    if has_torch:
        torch.manual_seed(20261224)
        v_sz = 32
        lg_p = torch.randn(24, v_sz, requires_grad=True)
        lg_n = torch.randn(20, v_sz, requires_grad=True)
        lg_r = torch.randn(24, v_sz, requires_grad=True)
        r_p = {"input_ids": [1, IMAGE_TOKEN_ID % v_sz, 3, 4] + [i % v_sz for i in range(20)], "loss_start": 4, "row_hex": mm_a}
        r_n = {"input_ids": [1, IMAGE_TOKEN_ID % v_sz, 3, 4] + [(i + 2) % v_sz for i in range(16)], "loss_start": 4, "row_hex": mm_b}
        assert pytorch_b30_row_key(r_p) == mm_a and pytorch_b30_row_key(r_n) == mm_b
        m_p = np.array([2.5] * 4 + [1.0] * 4 + [0.0] * 12, dtype=np.float32)
        m_n = np.array([2.5] * 3 + [1.0] * 3 + [0.0] * 10, dtype=np.float32)
        rel_p = np.array([8, 10, 17, 19], dtype=np.int64)
        w_p = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        rel_r = np.array([1, 5, 11, 18], dtype=np.int64)
        w_r = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        ent_p = {
            "kl_rel": torch.from_numpy(rel_p),
            "topk_idx": torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(len(rel_p), -1).contiguous(),
            "topk_logp": torch.full((len(rel_p), 8), -math.log(8.0), dtype=torch.float32),
        }
        ent_r = {
            "kl_rel": torch.from_numpy(rel_r),
            "topk_idx": torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(len(rel_r), -1).contiguous(),
            "topk_logp": torch.full((len(rel_r), 8), -math.log(8.0), dtype=torch.float32),
        }
        lp_p = PT.chunked_masked_mean_logp(lg_p, r_p, m_p, chunk_size=6)
        lp_n = PT.chunked_masked_mean_logp(lg_n, r_n, m_n, chunk_size=6)
        margin = (lp_p - float(lp_p.detach())) - (lp_n - float(lp_n.detach()))
        ti_p, tl_p = PT.select_cached_topk_for_rel(ent_p, rel_p, lg_p.device)
        ti_r, tl_r = PT.select_cached_topk_for_rel(ent_r, rel_r, lg_r.device)
        kl_p = sparse_topk_teacher_kl(lg_p[torch.from_numpy(rel_p + 3)], ti_p, tl_p, torch.from_numpy(w_p))
        kl_r = sparse_topk_teacher_kl(lg_r[torch.from_numpy(rel_r + 3)], ti_r, tl_r, torch.from_numpy(w_r))
        loss = 0.5 * 0.5 * (F.softplus(-cfg.beta * margin) - cfg.lam_rpo * lp_p + cfg.lam_kl * kl_p) + cfg.lam_ret_kl * kl_r
        assert torch.isfinite(loss)
        loss.backward()
        assert lg_p.grad is not None and float(lg_p.grad.abs().sum().item()) > 0.0
        assert lg_n.grad is not None and float(lg_n.grad.abs().sum().item()) > 0.0
        assert lg_r.grad is not None and float(lg_r.grad.abs().sum().item()) > 0.0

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
    ap.add_argument("--selected-step", type=int, default=120)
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
    ap.add_argument("--mm-images-tar", type=Path, default=REPO_ROOT / "data" / "tinyerc5_1214_mm1_images.tar.gz")
    ap.add_argument(
        "--rehydrate-mm1-jsonl",
        type=Path,
        default=None,
        help="Optional path to export the 226 unique mm1_ rows hydrated with base64 PNGs for MLX mxfp4_b20_produce.py --rows-jsonl",
    )
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    cfg = TinyERC5Config(
        steps=args.steps,
        selected_step=args.selected_step,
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
    if args.rehydrate_mm1_jsonl is not None:
        n_mm = export_rehydrated_mm1_rows_jsonl(step_records, holdout_records, args.mm_images_tar, args.rehydrate_mm1_jsonl)
        print(f"[train_tinyerc5_dpo] Rehydrated {n_mm} unique mm1_ multimodal rows -> {args.rehydrate_mm1_jsonl}")
        return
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
        "mm_images_tar": str(args.mm_images_tar.relative_to(REPO_ROOT) if args.mm_images_tar.is_relative_to(REPO_ROOT) else args.mm_images_tar),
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
            row_key_fn=row_entry_hex,
            source_export="tiny-erc5-dpo",
            selected_step=cfg.selected_step,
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
            preset_name="tiny-erc5",
            source_export="tiny-erc5-dpo-pytorch",
            row_key_fn=pytorch_b30_row_key,
            selected_step=cfg.selected_step,
            mm_images_tar=args.mm_images_tar,
        )
    print(f"[train_tinyerc5_dpo] Completed in {time.perf_counter() - t0:.1f}s -> {args.out_dir}")
    print(json.dumps(export_cfg, indent=2))


if __name__ == "__main__":
    main()
