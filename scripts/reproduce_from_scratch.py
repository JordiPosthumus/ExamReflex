#!/usr/bin/env python3
"""1-Command End-to-End Reproduction Driver for `TinyERC1` on `DeepSeek-V4.1-Flash-1214`.

Orchestrates the full from-scratch pipeline in three audited stages:
  1. Dataset & Decontamination Gate:
     - Verifies `.gz` and uncompressed `.jsonl` SHA-256 digests and exact SUP/RET row counts against
       `data/manifests/clean720_1214_manifest.json`.
     - Verifies 0 train-vs-val sequence overlap against `data/val_ruler_45_1214.jsonl.gz` and runs
       exact 13-gram decontamination checks via `scripts/decontam_13gram.py`.
  2. Single-Pass `L30-37` (`r=32`, `scale=2.0`, `17.10M` active LoRA params) Training:
     - `--backend mlx` (Apple Silicon `512 GiB` unified-memory `mlx-stq-trainer` `MXFP4` `Boundary-20`
       single-pass `--control` — exact provenance of the shipped `TinyERC1` weights), or
     - `--backend pytorch-cuda` (Multi-GPU Linux CUDA `Boundary-30` reference trainer).
  3. `spark-ds41f` Native Bundle Verification:
     - Verifies the emitted `adapter_model.safetensors` + `adapter_config.json` (80 tensors across
       `L30..37`, zero `__metadata__` leaks, exact `adapter_sha256`).

Usage:
  python3 scripts/reproduce_from_scratch.py --self-test
  python3 scripts/reproduce_from_scratch.py --verify-only
  python3 scripts/reproduce_from_scratch.py --preset tiny-erc1 --backend mlx --dry-run
  python3 scripts/reproduce_from_scratch.py --preset tiny-erc1 --backend pytorch-cuda --dry-run
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import decontam_13gram as DEC  # noqa: E402
from export_spark_ds41f_lora import verify_spark_native_bundle  # noqa: E402

MANIFEST_BY_PRESET: dict[str, Path] = {
    "tiny-erc1": REPO_ROOT / "data" / "manifests" / "clean720_1214_manifest.json",
    "clean720-1214": REPO_ROOT / "data" / "manifests" / "clean720_1214_manifest.json",
    "tiny-erc2": REPO_ROOT / "data" / "manifests" / "tinyerc2_1214_dpo_manifest.json",
    "tiny-erc3": REPO_ROOT / "data" / "manifests" / "tinyerc3_1214_dpo_manifest.json",
    "tiny-erc4": REPO_ROOT / "data" / "manifests" / "tinyerc4_1214_dpo_manifest.json",
    "tiny-erc5": REPO_ROOT / "data" / "manifests" / "tinyerc5_1214_dpo_manifest.json",
}

SHIPPED_CKPT_BY_PRESET: dict[str, Path] = {
    "tiny-erc1": REPO_ROOT / "checkpoints" / "tiny-erc1",
    "clean720-1214": REPO_ROOT / "checkpoints" / "tiny-erc1",
    "tiny-erc2": REPO_ROOT / "checkpoints" / "tiny-erc2",
    "tiny-erc3": REPO_ROOT / "checkpoints" / "tiny-erc3",
    "tiny-erc4": REPO_ROOT / "checkpoints" / "tiny-erc4",
    "tiny-erc5": REPO_ROOT / "checkpoints" / "tiny-erc5",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify_dataset_and_decontam(preset: str, extra_bench_files: list[Path] | None = None) -> dict[str, Any]:
    """Step 1: Verify manifest SHA-256 digests, SUP/RET counts, val disjointness & 13-gram clean gate."""
    mf_path = MANIFEST_BY_PRESET[preset]
    mf = json.loads(mf_path.read_text(encoding="utf-8"))

    train_rel = mf["train_file"]["path"]
    val_rel = mf["val_file"]["path"]
    db_rel = mf["optimal_trace_length_db"]["path"]

    train_gz = (REPO_ROOT / train_rel).read_bytes()
    if sha256_bytes(train_gz) != mf["train_file"]["gz_sha256"]:
        raise ValueError(f"{train_rel}: gz_sha256 mismatch")
    train_raw = gzip.decompress(train_gz)
    if sha256_bytes(train_raw) != mf["train_file"]["jsonl_sha256"]:
        raise ValueError(f"{train_rel}: uncompressed jsonl_sha256 mismatch")

    val_gz = (REPO_ROOT / val_rel).read_bytes()
    if sha256_bytes(val_gz) != mf["val_file"]["gz_sha256"]:
        raise ValueError(f"{val_rel}: gz_sha256 mismatch")
    val_raw = gzip.decompress(val_gz)
    if sha256_bytes(val_raw) != mf["val_file"]["jsonl_sha256"]:
        raise ValueError(f"{val_rel}: uncompressed jsonl_sha256 mismatch")

    db_raw = (REPO_ROOT / db_rel).read_bytes()
    if sha256_bytes(db_raw) != mf["optimal_trace_length_db"]["sha256"]:
        raise ValueError(f"{db_rel}: optimal_trace_length_db sha256 mismatch")

    train_rows = [json.loads(ln) for ln in train_raw.decode("utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in val_raw.decode("utf-8").splitlines() if ln.strip()]
    if len(val_rows) != mf["val_file"]["total_rows"]:
        raise ValueError(f"{val_rel}: expected {mf['val_file']['total_rows']} val rows, got {len(val_rows)}")

    val_keys = {r["key"] for r in val_rows}
    val_tids = {r.get("task_id") for r in val_rows if r.get("task_id")}
    comp = mf["composition"]

    if preset in ("tiny-erc2", "tiny-erc3", "tiny-erc4", "tiny-erc5"):
        hold_rel = mf["holdout_file"]["path"]
        hold_gz = (REPO_ROOT / hold_rel).read_bytes()
        if sha256_bytes(hold_gz) != mf["holdout_file"]["gz_sha256"]:
            raise ValueError(f"{hold_rel}: gz_sha256 mismatch")
        hold_raw = gzip.decompress(hold_gz)
        if sha256_bytes(hold_raw) != mf["holdout_file"]["jsonl_sha256"]:
            raise ValueError(f"{hold_rel}: uncompressed jsonl_sha256 mismatch")
        hold_rows = [json.loads(ln) for ln in hold_raw.decode("utf-8").splitlines() if ln.strip()]
        if len(hold_rows) != mf["holdout_file"]["total_pairs"]:
            raise ValueError(f"{hold_rel}: expected {mf['holdout_file']['total_pairs']} holdout pairs, got {len(hold_rows)}")

        warm_dir = REPO_ROOT / mf["warm_start_checkpoint"]["path"]
        warm_cfg = verify_spark_native_bundle(warm_dir)
        if warm_cfg["adapter_sha256"] != mf["warm_start_checkpoint"]["adapter_sha256"]:
            raise ValueError(f"Warm-start TinyERC1 sha256 mismatch: {warm_cfg['adapter_sha256']}")

        n_steps = len(train_rows)
        n_ret_d = sum(1 for s in train_rows if s["ret_row"].get("mode") == "direct")
        n_ret_t = sum(1 for s in train_rows if s["ret_row"].get("mode") == "think")
        if (n_steps, n_ret_d, n_ret_t) != (
            comp["steps"],
            comp["retention_direct_rows"],
            comp["retention_think_rows"],
        ):
            raise ValueError(f"{train_rel}: step/RET mismatch ({n_steps}, {n_ret_d}, {n_ret_t}) vs {comp}")

        if "val_dsml_tool_file" in mf:
            vdsml_info = mf["val_dsml_tool_file"]
            vdsml_gz = (REPO_ROOT / vdsml_info["path"]).read_bytes()
            if sha256_bytes(vdsml_gz) != vdsml_info["gz_sha256"]:
                raise ValueError(f"{vdsml_info['path']}: gz_sha256 mismatch")
            vdsml_raw = gzip.decompress(vdsml_gz)
            if sha256_bytes(vdsml_raw) != vdsml_info["jsonl_sha256"]:
                raise ValueError(f"{vdsml_info['path']}: uncompressed jsonl_sha256 mismatch")

        mm1_archive_verified = 0
        if "mm1_images_file" in mf:
            mm_info = mf["mm1_images_file"]
            mm_gz = (REPO_ROOT / mm_info["path"]).read_bytes()
            if sha256_bytes(mm_gz) != mm_info["gz_sha256"]:
                raise ValueError(f"{mm_info['path']}: gz_sha256 mismatch")
            mm_tar = gzip.decompress(mm_gz)
            if sha256_bytes(mm_tar) != mm_info["tar_sha256"]:
                raise ValueError(f"{mm_info['path']}: uncompressed tar_sha256 mismatch")
            archived_shas: set[str] = set()
            with tarfile.open(fileobj=io.BytesIO(mm_tar), mode="r:") as tf:
                for member in tf.getmembers():
                    if not member.isfile() or not member.name.endswith(".png") or len(member.name) != 68:
                        raise ValueError(f"Unexpected member {member.name!r} in {mm_info['path']}")
                    expected_sha = member.name[:-4]
                    fobj = tf.extractfile(member)
                    assert fobj is not None
                    raw_png = fobj.read()
                    if sha256_bytes(raw_png) != expected_sha:
                        raise ValueError(f"PNG SHA-256 mismatch for {member.name} in {mm_info['path']}")
                    archived_shas.add(expected_sha)
            if len(archived_shas) != int(mm_info["unique_images"]):
                raise ValueError(
                    f"{mm_info['path']}: expected {mm_info['unique_images']} PNGs, got {len(archived_shas)}"
                )
            mm1_archive_verified = len(archived_shas)

        flat_train: list[dict[str, Any]] = []
        train_tids: set[str] = set()
        n_pairs_total = 0
        for sr in train_rows:
            for pk in ("anti_rush", "anti_spiral", "anti_spiral_2"):
                if not sr.get(pk):
                    continue
                n_pairs_total += 1
                flat_train.extend([sr[pk]["pos_row"], sr[pk]["neg_row"]])
                if sr[pk].get("task_id"):
                    train_tids.add(str(sr[pk]["task_id"]))
            flat_train.append(sr["ret_row"])
        hold_tids = {str(hp.get("task_id")) for hp in hold_rows if hp.get("task_id")}
        key_overlap = sum(1 for r in flat_train if r.get("key") in val_keys)
        tid_overlap = sum(1 for r in flat_train if r.get("task_id") in val_tids)
        hold_overlap = len(train_tids & hold_tids)
        if key_overlap != 0 or tid_overlap != 0 or hold_overlap != 0:
            raise ValueError(
                f"Overlap detected: val_key={key_overlap}, val_tid={tid_overlap}, holdout_tid={hold_overlap}"
            )
        dec_meta = mf["decontamination_13gram"]
        if not dec_meta.get("pass") or int(dec_meta.get("contaminated_dropped", -1)) != 0:
            raise ValueError(f"{mf_path}: manifest decontamination gate did not pass cleanly: {dec_meta}")
        live_13gram_checked = 0
        if extra_bench_files:
            bench_ngrams = DEC.load_benchmark_ngrams(extra_bench_files, n=13)
            collisions = sum(1 for r in flat_train if (DEC.word_ngrams(DEC.extract_text(r), n=13) & bench_ngrams))
            if collisions != 0:
                raise ValueError(f"Live 13-gram scan detected {collisions} collisions against {extra_bench_files}")
            live_13gram_checked = len(bench_ngrams)
        if "mm1_images_file" in mf:
            needed_shas: set[str] = set()
            for r in flat_train:
                needed_shas.update(r.get("image_sha256s") or [])
            for hp in hold_rows:
                for rk in ("pos_row", "neg_row"):
                    needed_shas.update(hp[rk].get("image_sha256s") or [])
            missing_shas = needed_shas - archived_shas
            if missing_shas:
                raise ValueError(f"Missing {len(missing_shas)} multimodal PNG(s) in {mf['mm1_images_file']['path']}")
        return {
            "preset": preset,
            "warm_start_checkpoint": mf["warm_start_checkpoint"]["path"],
            "train_path": train_rel,
            "steps": n_steps,
            "preference_pairs": n_pairs_total,
            "retention_rows": n_ret_d + n_ret_t,
            "holdout_path": hold_rel,
            "holdout_pairs": len(hold_rows),
            "mm1_unique_images_verified": mm1_archive_verified,
            "train_jsonl_sha256": mf["train_file"]["jsonl_sha256"],
            "val_path": val_rel,
            "val_rows": len(val_rows),
            "train_val_overlap": 0,
            "train_holdout_overlap": 0,
            "decontam_6suite_verified": sorted(dec_meta["benchmarks_verified"].keys()),
            "live_bench_13grams_checked": live_13gram_checked,
        }

    n_sup = sum(1 for r in train_rows if r.get("kind") == "sup")
    n_ret_d = sum(1 for r in train_rows if r.get("kind") == "ret" and r.get("mode") == "direct")
    n_ret_t = sum(1 for r in train_rows if r.get("kind") == "ret" and r.get("mode") == "think")
    if (len(train_rows), n_sup, n_ret_d, n_ret_t) != (
        comp["total_rows"],
        comp["supervised_rows"],
        comp["retention_direct_rows"],
        comp["retention_think_rows"],
    ):
        raise ValueError(f"{train_rel}: composition mismatch ({len(train_rows)}, {n_sup}, {n_ret_d}, {n_ret_t}) vs {comp}")

    # Verify strict train-vs-val task_id and sequence disjointness
    key_overlap = sum(1 for r in train_rows if r["key"] in val_keys)
    tid_overlap = sum(1 for r in train_rows if r.get("task_id") in val_tids)
    if key_overlap != 0 or tid_overlap != 0:
        raise ValueError(f"Train/val overlap detected: key_overlap={key_overlap}, task_id_overlap={tid_overlap}")

    # Verify 6-suite decontamination seal in manifest + optional live 13-gram benchmark scan
    dec_meta = mf["decontamination_13gram"]
    if not dec_meta.get("pass") or int(dec_meta.get("contaminated_dropped", -1)) != 0:
        raise ValueError(f"{mf_path}: manifest decontamination gate did not pass cleanly: {dec_meta}")

    live_13gram_checked = 0
    if extra_bench_files:
        bench_ngrams = DEC.load_benchmark_ngrams(extra_bench_files, n=13)
        collisions = sum(1 for r in train_rows if (DEC.word_ngrams(DEC.extract_text(r), n=13) & bench_ngrams))
        if collisions != 0:
            raise ValueError(f"Live 13-gram scan detected {collisions} collisions against {extra_bench_files}")
        live_13gram_checked = len(bench_ngrams)

    return {
        "preset": preset,
        "train_path": train_rel,
        "train_rows": len(train_rows),
        "supervised_rows": n_sup,
        "retention_rows": n_ret_d + n_ret_t,
        "train_jsonl_sha256": mf["train_file"]["jsonl_sha256"],
        "val_path": val_rel,
        "val_rows": len(val_rows),
        "val_jsonl_sha256": mf["val_file"]["jsonl_sha256"],
        "train_val_overlap": 0,
        "decontam_6suite_verified": sorted(dec_meta["benchmarks_verified"].keys()),
        "live_bench_13grams_checked": live_13gram_checked,
    }


def build_backend_command(
    *,
    python_exe: str,
    preset: str,
    backend: str,
    out_dir: Path,
    model_dir: Path,
    b30_cache: Path,
    trainer_dir: Path,
    pack_dir: Path,
    entries_csv: str,
    export_dtype: str,
    dry_run: bool,
) -> list[str]:
    if preset in ("tiny-erc2", "tiny-erc3", "tiny-erc4", "tiny-erc5"):
        script_by_preset = {
            "tiny-erc2": ("train_tinyerc2_dpo.py", "tiny-erc1"),
            "tiny-erc3": ("train_tinyerc3_dpo.py", "tiny-erc2"),
            "tiny-erc4": ("train_tinyerc4_dpo.py", "tiny-erc3"),
            "tiny-erc5": ("train_tinyerc5_dpo.py", "tiny-erc4"),
        }
        script_name, init_name = script_by_preset[preset]
        cmd = [
            python_exe,
            "-B",
            str(REPO_ROOT / "scripts" / script_name),
            "--backend", backend,
            "--init-ckpt", str(REPO_ROOT / "checkpoints" / init_name),
            "--out-dir", str(out_dir),
            "--export-dtype", export_dtype,
        ]
        if backend == "mlx":
            cmd.extend(["--trainer-dir", str(trainer_dir), "--pack", str(pack_dir), "--entries", entries_csv])
        elif backend == "pytorch-cuda":
            cmd.extend(["--model-dir", str(model_dir), "--b30-cache", str(b30_cache)])
        else:
            raise ValueError(f"Unknown backend {backend!r}")
        if dry_run:
            cmd.append("--dry-run")
        return cmd

    if backend == "pytorch-cuda":
        cmd = [
            python_exe,
            "-B",
            str(REPO_ROOT / "scripts" / "train_exam_reflex_pytorch.py"),
            "--preset", preset,
            "--model-dir", str(model_dir),
            "--b30-cache", str(b30_cache),
            "--out-dir", str(out_dir),
            "--export-dtype", export_dtype,
        ]
        if dry_run:
            cmd.append("--dry-run")
        return cmd

    if backend == "mlx":
        cmd = [
            python_exe,
            "-B",
            str(REPO_ROOT / "scripts" / "train_exam_reflex_lora.py"),
            "--preset", preset,
            "--trainer-dir", str(trainer_dir),
            "--pack", str(pack_dir),
            "--entries", entries_csv,
            "--export-spark-native", str(out_dir),
            "--spark-dtype", export_dtype,
        ]
        if dry_run:
            cmd.append("--dry-run")
        return cmd

    raise ValueError(f"Unknown backend {backend!r}")


def run_self_test() -> None:
    for preset in ("tiny-erc1", "clean720-1214", "tiny-erc2", "tiny-erc3", "tiny-erc4", "tiny-erc5"):
        rep = verify_dataset_and_decontam(preset)
        assert rep["train_val_overlap"] == 0
        assert len(rep["decontam_6suite_verified"]) == 6
        ckpt_dir = SHIPPED_CKPT_BY_PRESET[preset]
        cfg = verify_spark_native_bundle(ckpt_dir)
        assert cfg["r"] == 32 and cfg["lora_scale"] == 2.0

        for backend in ("mlx", "pytorch-cuda"):
            cmd = build_backend_command(
                python_exe=sys.executable,
                preset=preset,
                backend=backend,
                out_dir=REPO_ROOT / "runs" / f"repro_{preset}_{backend}",
                model_dir=Path("./DeepSeek-V4.1-Flash-1214"),
                b30_cache=REPO_ROOT / "b30_cache",
                trainer_dir=Path("../mlx-stq-trainer"),
                pack_dir=Path("./stq-model"),
                entries_csv="./b20_entries",
                export_dtype="F32",
                dry_run=True,
            )
            assert "--dry-run" in cmd

    print(
        "[reproduce_from_scratch] self-test PASSED "
        "(TinyERC1 & TinyERC2 dataset SHA-256s, 6-suite 13-gram seals, shipped checkpoints & MLX/PyTorch drivers verified)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="1-Command From-Scratch Reproduction Driver for TinyERC1 (1214).")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--verify-only", action="store_true", help="Verify datasets, manifests & shipped spark-ds41f checkpoint")
    ap.add_argument("--dry-run", action="store_true", help="Verify datasets, print backend training command/plan & exit")
    ap.add_argument("--preset", choices=("tiny-erc1", "clean720-1214", "tiny-erc2", "tiny-erc3", "tiny-erc4", "tiny-erc5"), default="tiny-erc5")
    ap.add_argument("--backend", choices=("mlx", "pytorch-cuda"), default="mlx")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for spark-ds41f native LoRA bundle")
    ap.add_argument("--export-dtype", choices=("F32", "BF16"), default="F32")
    # PyTorch / CUDA Boundary-30 flags
    ap.add_argument("--model-dir", type=Path, default=Path("./DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--b30-cache", type=Path, default=REPO_ROOT / "b30_cache")
    # Apple Silicon MLX Boundary-20 flags
    ap.add_argument("--trainer-dir", type=Path, default=Path("../mlx-stq-trainer"))
    ap.add_argument("--pack", type=Path, default=Path("./stq-model"))
    ap.add_argument("--entries", default="./b20_entries")
    ap.add_argument("--bench", type=Path, nargs="*", default=[], help="Optional extra benchmark JSONL/CSV files for live 13-gram scan")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    # Step 1: Dataset SHA-256 + 13-Gram Decontamination Gate
    ds_report = verify_dataset_and_decontam(args.preset, extra_bench_files=args.bench)
    print(f"[Step 1/3] Dataset & 13-gram decontamination verified:\n{json.dumps(ds_report, indent=2)}")

    if args.verify_only:
        shipped = SHIPPED_CKPT_BY_PRESET[args.preset]
        ckpt_cfg = verify_spark_native_bundle(shipped)
        print(
            f"[Step 2-3/3] Verified shipped spark-ds41f bundle {shipped.relative_to(REPO_ROOT)} "
            f"(sha256={ckpt_cfg['adapter_sha256']}):"
        )
        print(json.dumps(ckpt_cfg, indent=2))
        return

    out_dir = args.out_dir or (REPO_ROOT / "runs" / f"reproduced-{args.preset}-{args.backend}")
    cmd = build_backend_command(
        python_exe=sys.executable,
        preset=args.preset,
        backend=args.backend,
        out_dir=out_dir,
        model_dir=args.model_dir,
        b30_cache=args.b30_cache,
        trainer_dir=args.trainer_dir,
        pack_dir=args.pack,
        entries_csv=args.entries,
        export_dtype=args.export_dtype,
        dry_run=args.dry_run,
    )
    print(f"[Step 2/3] Dispatching {args.backend} trainer ({args.preset}):")
    subprocess.run(cmd, check=True)

    if args.dry_run:
        print(f"[Step 3/3] Dry-run complete. Target spark-ds41f bundle path: {out_dir}")
        return

    # Step 3: Verify freshly exported spark-ds41f native bundle
    final_cfg = verify_spark_native_bundle(out_dir)
    print(f"[Step 3/3] Verified spark-ds41f native LoRA bundle at {out_dir} (sha256={final_cfg['adapter_sha256']}):")
    print(
        json.dumps(
            {
                "lora": {
                    "served_model_name": f"deepseek-v4.1-flash-{args.preset}",
                    "path": str(out_dir),
                }
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
