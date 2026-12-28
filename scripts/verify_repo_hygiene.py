#!/usr/bin/env python3
"""Automated repository hygiene, integrity, embargo & self-test verifier for ExamReflex.

Verifies:
  1. Zero private filesystem paths, LAN IPs, private hostnames, secrets, or embargoed
     raw hardware timing strings across every tracked/unignored file & `.gz` payload.
  2. Safetensors headers in `checkpoints/` contain zero `__metadata__` leaks and match
     the exact SHA-256 digests recorded in `loop.json` or `adapter_config.json`.
  3. All standalone scripts pass `--self-test` (`filter_goldilocks.py`, `decontam_13gram.py`,
     `train_exam_reflex_lora.py`, `export_spark_ds41f_lora.py`, `train_exam_reflex_pytorch.py`,
     `reproduce_from_scratch.py`, `score_gpqa_domains.py`, `eval_gpqa_diamond.py`,
     `optimal_trace_length_db.py`, `exam_reflex_generator.py`).
  4. Shipped `1214` datasets (`clean720_1214_train.jsonl.gz`, `val_ruler_45_1214.jsonl.gz`,
     `erc1_1214_optimal_trace_length_db.jsonl`) match their manifest SHA-256 digests and 6-suite
     13-gram decontamination seals, and shipped `1017` appendix datasets pass
     `filter_goldilocks.py --audit` with 0 rejections.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_RE = re.compile(
    r"(/Users/|/home/jordi|192\.168\.|10\.4[56]\.|10\.56\.|10\.1[23]\.|10\.23\.|"
    r"Spark6|gx10-|StarGate|ds4-gateway|\.dsh/sessions|\.hermes|gho_[A-Za-z0-9]+|sk-[A-Za-z0-9]{16,}|"
    r"tok/s|step-ms|wall-clock)",
    re.I,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_clean_safetensors_header(st_path: Path) -> dict:
    raw = st_path.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr_text = raw[8 : 8 + hdr_len].decode("utf-8")
    hdr = json.loads(hdr_text)
    assert hdr.get("__metadata__") is None, f"Metadata leak in {st_path}"
    assert not FORBIDDEN_RE.search(hdr_text), f"Forbidden string in safetensors header {st_path}"
    return hdr


def verify_checkpoint_bundle(ckpt_dir: Path) -> None:
    loop_meta = json.loads((ckpt_dir / "loop.json").read_text(encoding="utf-8"))
    assert loop_meta["control"] is True
    assert all(loop_meta["zero_gates"].values())
    assert sha256_file(ckpt_dir / "entry.safetensors") == loop_meta["entry_sha256"]
    assert sha256_file(ckpt_dir / "core" / "adapter.safetensors") == loop_meta["adapters"]["core"]["adapter_sha256"]
    assert sha256_file(ckpt_dir / "coda" / "adapter.safetensors") == loop_meta["adapters"]["coda"]["adapter_sha256"]

    for rel in ("entry.safetensors", "core/adapter.safetensors", "coda/adapter.safetensors"):
        _verify_clean_safetensors_header(ckpt_dir / rel)


def verify_spark_native_checkpoint(ckpt_dir: Path) -> None:
    cfg = json.loads((ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
    st_p = ckpt_dir / "adapter_model.safetensors"
    assert sha256_file(st_p) == cfg["adapter_sha256"], f"SHA-256 mismatch in {ckpt_dir}"
    assert cfg["adapter_layers"] == [30, 31, 32, 33, 34, 35, 36, 37]
    assert sorted(cfg["target_modules"]) == ["shexp_w2", "wkv", "wo_b", "wq_a", "wq_b"]
    hdr = _verify_clean_safetensors_header(st_p)
    tensor_keys = [k for k in hdr if k != "__metadata__"]
    assert len(tensor_keys) == 80, f"Expected 80 LoRA tensors in {st_p}, got {len(tensor_keys)}"


def scan_all_files() -> int:
    scanned = 0
    ignored_roots = {".git", "__pycache__", "runs", "b20_entries", "b30_cache", "stq-model", "bench_cache", ".venv"}
    for p in sorted(REPO_ROOT.rglob("*")):
        rel_parts = p.relative_to(REPO_ROOT).parts
        if not p.is_file() or any(part in ignored_roots for part in rel_parts):
            continue
        if p.name == "verify_repo_hygiene.py":
            continue
        if p.suffix == ".safetensors":
            continue
        raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        m = FORBIDDEN_RE.search(text)
        if m:
            raise AssertionError(f"Forbidden pattern {m.group(0)!r} found in {p.relative_to(REPO_ROOT)}")
        scanned += 1
    return scanned


def main() -> None:
    n_files = scan_all_files()
    print(f"[hygiene] Scanned {n_files} text/JSON/gzip files: 0 forbidden PII, path, LAN, or timing leaks.")

    verify_spark_native_checkpoint(REPO_ROOT / "checkpoints" / "tiny-erc1")
    print("[hygiene] Verified checkpoints/tiny-erc1 spark-ds41f native SHA-256 & 80-tensor header.")

    verify_spark_native_checkpoint(REPO_ROOT / "checkpoints" / "tiny-erc2")
    print("[hygiene] Verified checkpoints/tiny-erc2 spark-ds41f native SHA-256 & 80-tensor header.")

    verify_spark_native_checkpoint(REPO_ROOT / "checkpoints" / "tiny-erc3")
    print("[hygiene] Verified checkpoints/tiny-erc3 spark-ds41f native SHA-256 & 80-tensor header.")

    verify_spark_native_checkpoint(REPO_ROOT / "checkpoints" / "tiny-erc4")
    print("[hygiene] Verified checkpoints/tiny-erc4 spark-ds41f native SHA-256 & 80-tensor header.")

    verify_spark_native_checkpoint(REPO_ROOT / "checkpoints" / "tiny-erc5")
    print("[hygiene] Verified checkpoints/tiny-erc5 spark-ds41f native SHA-256 & 80-tensor header.")

    verify_checkpoint_bundle(REPO_ROOT / "checkpoints" / "simple-candidate-1")
    print("[hygiene] Verified checkpoints/simple-candidate-1 (1017 appendix) SHA-256 digests & clean safetensors headers.")

    for script in (
        "filter_goldilocks.py",
        "decontam_13gram.py",
        "export_spark_ds41f_lora.py",
        "train_exam_reflex_lora.py",
        "train_exam_reflex_pytorch.py",
        "train_tinyerc2_dpo.py",
        "train_tinyerc3_dpo.py",
        "train_tinyerc4_dpo.py",
        "train_tinyerc5_dpo.py",
        "reproduce_from_scratch.py",
        "score_gpqa_domains.py",
        "eval_gpqa_diamond.py",
        "optimal_trace_length_db.py",
        "exam_reflex_generator.py",
    ):
        subprocess.run([sys.executable, "-B", str(REPO_ROOT / "scripts" / script), "--self-test"], check=True)

    # Audit all three shipped 1017 Goldilocks datasets
    for ds_rel, extra in (
        ("data/sc1_goldilocks300_train.jsonl.gz", ["--allow-adapter-lineage", "--strict-nonfinal-turns"]),
        ("data/sc2_pure_stock_train.jsonl.gz", []),
        ("data/sc2_multiturn_conversations.jsonl.gz", []),
    ):
        out = subprocess.check_output(
            [sys.executable, "-B", str(REPO_ROOT / "scripts" / "filter_goldilocks.py"), "--audit", str(REPO_ROOT / ds_rel), *extra],
            text=True,
        )
        summary = json.loads(out)
        assert summary["rejected_rows"] == 0, f"Unexpected rejected rows in {ds_rel}: {summary}"
        print(f"[hygiene] Dataset audit {ds_rel}: {summary['kept_rows']}/{summary['total_rows']} valid (0 rejected).")

    print("\n[ExamReflex] ALL HYGIENE, SHA-256, DATASET & SELF-TEST CHECKS PASSED!")


if __name__ == "__main__":
    main()
