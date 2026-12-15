#!/usr/bin/env python3
"""Automated repository hygiene, integrity, embargo & self-test verifier for ExamReflex.

Verifies:
  1. Zero private filesystem paths, LAN IPs, private hostnames, secrets, or embargoed
     raw hardware timing strings across every tracked/unignored file & `.gz` payload.
  2. Safetensors headers in `checkpoints/` contain zero `__metadata__` leaks and match
     the exact SHA-256 digests recorded in `loop.json`.
  3. All standalone scripts pass `--self-test` (`filter_goldilocks.py`, `decontam_13gram.py`,
     `train_exam_reflex_lora.py`, `score_gpqa_transferable_vs_arcane.py`, `eval_gpqa_diamond.py`).
  4. Shipped Goldilocks datasets (`sc1_goldilocks300_train.jsonl.gz`, `sc2_pure_stock_train.jsonl.gz`,
     `sc2_multiturn_conversations.jsonl.gz`) pass `filter_goldilocks.py --audit` with 0 rejections.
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


def verify_checkpoint_bundle(ckpt_dir: Path) -> None:
    loop_meta = json.loads((ckpt_dir / "loop.json").read_text(encoding="utf-8"))
    assert loop_meta["control"] is True
    assert all(loop_meta["zero_gates"].values())
    assert sha256_file(ckpt_dir / "entry.safetensors") == loop_meta["entry_sha256"]
    assert sha256_file(ckpt_dir / "core" / "adapter.safetensors") == loop_meta["adapters"]["core"]["adapter_sha256"]
    assert sha256_file(ckpt_dir / "coda" / "adapter.safetensors") == loop_meta["adapters"]["coda"]["adapter_sha256"]

    for rel in ("entry.safetensors", "core/adapter.safetensors", "coda/adapter.safetensors"):
        raw = (ckpt_dir / rel).read_bytes()
        hdr_len = struct.unpack("<Q", raw[:8])[0]
        hdr_text = raw[8 : 8 + hdr_len].decode("utf-8")
        hdr = json.loads(hdr_text)
        assert hdr.get("__metadata__") is None, f"Metadata leak in {ckpt_dir / rel}"
        assert not FORBIDDEN_RE.search(hdr_text), f"Forbidden string in safetensors header {rel}"


def scan_all_files() -> int:
    scanned = 0
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts:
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

    for ckpt_name in ("simple-candidate-1", "tiny-erc1"):
        ckpt_dir = REPO_ROOT / "checkpoints" / ckpt_name
        verify_checkpoint_bundle(ckpt_dir)
        print(f"[hygiene] Verified checkpoints/{ckpt_name} SHA-256 digests & clean safetensors headers.")

    for script in (
        "filter_goldilocks.py",
        "decontam_13gram.py",
        "train_exam_reflex_lora.py",
        "score_gpqa_transferable_vs_arcane.py",
        "eval_gpqa_diamond.py",
        "optimal_trace_length_db.py",
        "exam_reflex_generator.py",
    ):
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / script), "--self-test"], check=True)

    # Audit all three shipped datasets
    for ds_rel, extra in (
        ("data/sc1_goldilocks300_train.jsonl.gz", ["--allow-adapter-lineage", "--strict-nonfinal-turns"]),
        ("data/sc2_pure_stock_train.jsonl.gz", []),
        ("data/sc2_multiturn_conversations.jsonl.gz", []),
    ):
        out = subprocess.check_output(
            [sys.executable, str(REPO_ROOT / "scripts" / "filter_goldilocks.py"), "--audit", str(REPO_ROOT / ds_rel), *extra],
            text=True,
        )
        summary = json.loads(out)
        assert summary["rejected_rows"] == 0, f"Unexpected rejected rows in {ds_rel}: {summary}"
        print(f"[hygiene] Dataset audit {ds_rel}: {summary['kept_rows']}/{summary['total_rows']} valid (0 rejected).")

    print("\n[ExamReflex] ALL HYGIENE, SHA-256, DATASET & SELF-TEST CHECKS PASSED!")


if __name__ == "__main__":
    main()
