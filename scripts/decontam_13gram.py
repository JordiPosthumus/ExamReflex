#!/usr/bin/env python3
"""Standalone 13-gram benchmark decontamination filter & zero-overlap verifier.

Drops (or flags) any candidate training row whose normalized whitespace word 13-grams
collide with any benchmark prompt/question across `LiveCodeBench`, `GPQA Diamond`,
`Agentic19`, `HumanEval+`, `MBPP+`, or custom JSONL/CSV benchmark files.

Usage:
  python3 scripts/decontam_13gram.py --self-test
  python3 scripts/decontam_13gram.py --candidates data/sc2_multiturn_conversations.jsonl.gz --bench gpqa_diamond.csv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

WORD_RE = re.compile(r"[a-z0-9_]+")


def word_ngrams(text: str, n: int = 13) -> set[bytes]:
    """Return compact 16-byte blake2b digests of every normalized word n-gram in `text`."""
    toks = WORD_RE.findall((text or "").lower())
    if len(toks) < n:
        return set()
    out: set[bytes] = set()
    for i in range(len(toks) - n + 1):
        gram = " ".join(toks[i : i + n]).encode("utf-8")
        out.add(hashlib.blake2b(gram, digest_size=16).digest())
    return out


def extract_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        parts: list[str] = []
        for k in ("prompt", "question", "Question", "problem", "content", "reasoning_content", "canonical_solution"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                parts.append(v)
        if isinstance(obj.get("messages"), list):
            for m in obj["messages"]:
                parts.append(extract_text(m))
        return "\n".join(parts)
    if isinstance(obj, list):
        return "\n".join(extract_text(x) for x in obj)
    return ""


def load_benchmark_ngrams(paths: Iterable[Path], n: int = 13) -> set[bytes]:
    index: set[bytes] = set()
    for p in paths:
        raw = gzip.decompress(p.read_bytes()) if p.name.endswith(".gz") else p.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        if p.suffix.lower() == ".csv":
            for row in csv.DictReader(text.splitlines()):
                index |= word_ngrams(extract_text(row), n=n)
        elif p.suffix.lower() == ".json" or p.name.lower().endswith(".json.gz"):
            index |= word_ngrams(extract_text(json.loads(text)), n=n)
        else:
            for ln in text.splitlines():
                if ln.strip():
                    index |= word_ngrams(extract_text(json.loads(ln)), n=n)
    return index


def run_self_test() -> None:
    bench_prompt = (
        "Given a directed acyclic graph with n vertices and m weighted edges compute "
        "the lexicographically smallest topological ordering subject to deadline constraints."
    )
    clean_trace = (
        "Implement an LRU cache in Python with O(1) get and put operations using an "
        "ordered dictionary and verify edge cases with pytest."
    )
    leaked_trace = (
        "Let us solve this step by step: given a directed acyclic graph with n vertices "
        "and m weighted edges compute the lexicographically smallest ordering."
    )
    bench_set = word_ngrams(bench_prompt, n=13)
    assert len(bench_set) > 0
    assert word_ngrams(clean_trace, n=13).isdisjoint(bench_set), "Clean trace falsely flagged!"
    assert not word_ngrams(leaked_trace, n=13).isdisjoint(bench_set), "Leaked 13-gram missed!"
    print("[decontam_13gram] self-test PASSED (exact 13-gram collision & clean separation verified).")


def main() -> None:
    ap = argparse.ArgumentParser(description="13-gram benchmark decontamination filter & verifier.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--candidates", type=Path, help="Input .jsonl or .jsonl.gz candidate traces")
    ap.add_argument("--bench", type=Path, nargs="*", default=[], help="Benchmark .jsonl or .csv files")
    ap.add_argument("--out", type=Path, help="Clean output .jsonl file")
    ap.add_argument("--n", type=int, default=13)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.candidates or not args.bench:
        ap.error("Provide --self-test or both --candidates <file> and --bench <files...>.")

    bench_set = load_benchmark_ngrams(args.bench, n=args.n)
    raw = gzip.decompress(args.candidates.read_bytes()) if args.candidates.name.endswith(".gz") else args.candidates.read_bytes()
    rows = [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]

    kept = []
    dropped = 0
    for r in rows:
        if word_ngrams(extract_text(r), n=args.n) & bench_set:
            dropped += 1
        else:
            kept.append(r)

    print(json.dumps({
        "candidates": str(args.candidates),
        "benchmark_13grams_indexed": len(bench_set),
        "total_rows": len(rows),
        "clean_rows": len(kept),
        "contaminated_dropped": dropped,
    }, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
