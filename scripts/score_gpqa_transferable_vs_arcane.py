#!/usr/bin/env python3
"""Pre-Registered `GPQA Transferable` (96 Qs) vs. `GPQA Arcane` (102 Qs) Partition Verifier & Scorer.

Partition Rule (100% deterministic from Rein et al.'s official `gpqa_diamond.csv` `Subdomain` column,
blind to any model's per-question pass/fail outcomes, frozen with SHA-256 `e744fec2...`):
  - `GPQA Transferable` (96 questions):
      * Quantum Mechanics (25)
      * Chemistry (general) (20)
      * Physics (general) (19)
      * Astrophysics (13)
      * Relativistic Mechanics (7)
      * Electromagnetism and Photonics (6)
      * Genetics (4)
      * Optics and Acoustics (1)
      * Condensed Matter Physics (1)
  - `GPQA Arcane` (102 questions):
      * Organic Chemistry (72)
      * Molecular Biology (15)
      * High-energy particle physics (14)
      * Inorganic Chemistry (1)

Usage (zero external dependencies):
  python3 scripts/score_gpqa_transferable_vs_arcane.py --self-test
  python3 scripts/score_gpqa_transferable_vs_arcane.py --outcomes receipts/sc1_1pass/gpqa_diamond_outcomes.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_MANIFEST = REPO_ROOT / "data" / "gpqa_transferable_vs_arcane.json"
DEFAULT_SC1_OUTCOMES = REPO_ROOT / "receipts" / "sc1_1pass" / "gpqa_diamond_outcomes.jsonl"
EXPECTED_PARTITION_SHA256 = "e744fec2ebd094911d174dd540af662ba72f216fce280baa2d207da9218d2281"

TRANSFERABLE_SUBDOMAINS = frozenset({
    "Quantum Mechanics",
    "Chemistry (general)",
    "Physics (general)",
    "Astrophysics",
    "Relativistic Mechanics",
    "Electromagnetism and Photonics",
    "Genetics",
    "Optics and Acoustics",
    "Condensed Matter Physics",
})

ARCANE_SUBDOMAINS = frozenset({
    "Organic Chemistry",
    "Molecular Biology",
    "High-energy particle physics",
    "Inorganic Chemistry",
})


def load_and_verify_manifest(manifest_path: Path = FROZEN_MANIFEST) -> list[dict[str, Any]]:
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = doc["items"]
    assert len(items) == 198, f"Expected 198 GPQA Diamond items, got {len(items)}"
    for it in items:
        sub = it["subdomain"]
        expected_split = "transferable" if sub in TRANSFERABLE_SUBDOMAINS else "arcane"
        assert sub in TRANSFERABLE_SUBDOMAINS or sub in ARCANE_SUBDOMAINS, f"Unknown subdomain: {sub}"
        assert it["split"] == expected_split, f"Split mismatch on {it}"
    canonical = json.dumps(items, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sha = hashlib.sha256(canonical).hexdigest()
    assert sha == EXPECTED_PARTITION_SHA256, f"Partition SHA-256 mismatch: {sha} != {EXPECTED_PARTITION_SHA256}"
    n_t = sum(1 for x in items if x["split"] == "transferable")
    n_a = sum(1 for x in items if x["split"] == "arcane")
    assert (n_t, n_a) == (96, 102), (n_t, n_a)
    return items


def score_outcomes(outcomes_jsonl: Path, items: list[dict[str, Any]]) -> dict[str, Any]:
    by_q: dict[int, list[dict[str, Any]]] = {i: [] for i in range(198)}
    for ln in outcomes_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        qi = int(r["q_idx"] if r.get("q_idx") is not None else r["idx"])
        by_q[qi].append(r)

    q_acc = {qi: sum(1.0 if x.get("correct") else 0.0 for x in arr) / max(1, len(arr)) for qi, arr in by_q.items()}
    q_tok = {qi: statistics.median([int(x.get("completion_tokens") or 0) for x in arr] or [0]) for qi, arr in by_q.items()}

    t_idxs = [x["q_idx"] for x in items if x["split"] == "transferable"]
    a_idxs = [x["q_idx"] for x in items if x["split"] == "arcane"]
    o_idxs = [x["q_idx"] for x in items if x["subdomain"] == "Organic Chemistry"]
    qm_idxs = [x["q_idx"] for x in items if x["subdomain"] == "Quantum Mechanics"]

    def _summarize(idxs: list[int]) -> dict[str, Any]:
        passes = sum(q_acc[i] for i in idxs)
        mean_p = passes / len(idxs)
        med_t = statistics.median([q_tok[i] for i in idxs])
        rng = random.Random(20261210)
        boots = sorted(
            sum(q_acc[rng.choice(idxs)] for _ in range(len(idxs))) / len(idxs)
            for _ in range(4000)
        )
        return {
            "n": len(idxs),
            "passes": round(passes, 2),
            "acc_pct": round(100.0 * mean_p, 2),
            "ci95_pct": [round(100.0 * boots[100], 2), round(100.0 * boots[3900], 2)],
            "median_tokens": round(float(med_t), 1),
        }

    t_sum = _summarize(t_idxs)
    qm_sum = _summarize(qm_idxs)
    a_sum = _summarize(a_idxs)
    o_sum = _summarize(o_idxs)
    all_sum = _summarize(list(range(198)))
    return {
        "file": str(outcomes_jsonl.relative_to(REPO_ROOT) if outcomes_jsonl.is_relative_to(REPO_ROOT) else outcomes_jsonl),
        "partition_sha256": EXPECTED_PARTITION_SHA256,
        "transferable_96": t_sum,
        "quantum_mechanics_25": qm_sum,
        "arcane_102": a_sum,
        "organic_chem_72": o_sum,
        "overall_198": all_sum,
        "organic_chem_vs_transferable_token_ratio_x": round(o_sum["median_tokens"] / max(1.0, t_sum["median_tokens"]), 2),
        "organic_chem_vs_quantum_mech_token_ratio_x": round(o_sum["median_tokens"] / max(1.0, qm_sum["median_tokens"]), 2),
    }


def run_self_test() -> None:
    items = load_and_verify_manifest()
    res = score_outcomes(DEFAULT_SC1_OUTCOMES, items)
    assert res["transferable_96"]["acc_pct"] == 92.71, res
    assert res["quantum_mechanics_25"]["acc_pct"] == 100.0, res
    assert res["arcane_102"]["acc_pct"] == 90.20, res
    assert res["organic_chem_72"]["acc_pct"] == 87.50, res
    assert res["overall_198"]["acc_pct"] == 91.41, res
    assert res["organic_chem_vs_transferable_token_ratio_x"] == 5.61, res
    print("[score_gpqa_transferable_vs_arcane] self-test PASSED (SHA-256 & SC1 198/198 table verified).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Score GPQA Diamond runs by pre-registered Transferable vs. Arcane split.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--outcomes", type=Path, nargs="*", default=[DEFAULT_SC1_OUTCOMES], help="Path(s) to samples.jsonl or outcomes.jsonl")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    items = load_and_verify_manifest()
    for p in args.outcomes:
        target = (p / "samples.jsonl") if p.is_dir() else p
        print(json.dumps(score_outcomes(target, items), indent=2))


if __name__ == "__main__":
    main()
