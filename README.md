# ExamReflex — Un-Training the Benchmaxed Exam Reflex

Open-source weights, datasets, pre-registered `GPQA Transferable` vs. `GPQA Arcane` partition, 24-Rollout Optimal Trace-Length Database, and reproduction scripts accompanying our research series on [`jordisblog.com`](https://jordisblog.com).

> [!NOTE]
> **Navigating the Chain of Exploration (`Stages 2 & 3` — Active Repository)**
>
> 1. **Stage 1 — Recurrent-Depth Loop SFT & Stage-2 DPO (`AC-5` → `AC-7.1`):** [`dsv41-loop-train`](https://github.com/JordiPosthumus/dsv41-loop-train) & [`spark-ds41f-loop-data`](https://github.com/JordiPosthumus/spark-ds41f-loop-data) — our initial recurrent-depth loop adapters and datasets building on Jason Titus's `mlx-stq-trainer` and Christopher Owen's `spark-ds41f` PR #1357.
> 2. **Stage 2 — Causal Single-Pass Falsification & `GPQA` Exam-Reflex Split (`SC1` / `SC2`, *below*):** Proving a pure single-pass `17.39M`-parameter `L30–37` LoRA (`80%` frozen, zero loop, zero DPO) matches or beats the `31M–63M` looped stacks.
> 3. **Stage 3 — The 24-Rollout Optimal Trace-Length Database (`SC5`, *Phase II below*):** Replacing global shortest-of-N selection with empirical per-task `PASS`-vs-`FAIL` reasoning floors (`mastered_pure_reflex`, `overthinking_spiral`, `underthinking_floor`), plus `SC5-Dawn-Pilot` (`39`-row single-pass sanity check: `16/19` `Agentic19`, `16/16` `DSH + Hermes` @ `-14.8%` tokens, `17/20` `LCB v6 Hard-20` with `5/5` LeetCode Hard).
> 4. **Stage 4 — `TinyERC1` on `DeepSeek-V4.1-Flash-1214` (*Phase III below*):** Rebasing onto `DeepSeek-V4.1-Flash-1214` (`338` 24-rollout distributions) with our 5-Bar Left-Edge + 4-Pass Safe Plateau selector. Even at `20%` of target dataset scale (`180` rows, `72` steps), **`TinyERC1`** (`checkpoints/tiny-erc1`, `17.39M` single-pass `L30–37` LoRA) lifts `Agentic19` from **`16/19` (`84.2%`) → `18/19` (`94.7%`)** while cutting median tokens **`-35.5%`** (`-17.6%` mean), holds `24/24` on `GroundedFaith-Hard24` (`-5.0%` tokens) & `21/24` Direct (`0.0%` drift) & `16/16` `DSH + Hermes 16`, and hits `17/20` on `LCB v6 Hard-20` (`5/5` LeetCode Hard, `-26.5%` median tokens, `20.9k–25.5k` deep-search solves intact), paving the way for full `900`-row **`TinyERC1`**, **`NanoERC1`** (`8.70M`), and **`PicoERC1`** (`4.35M`).

---

## Why Does a `0.003%` Late-Layer LoRA on `300` Examples Do This?

When frontier labs optimize reasoning models for single-number academic leaderboards (*benchmaxing*), they inadvertently train an over-coached exam habit.

Sorting Rein et al.'s official **`GPQA Diamond`** (`198` questions) strictly by its published `Subdomain` column — with zero hand-picked questions — reveals why:
- **`36.4%` (`72 / 198`) of the entire benchmark is a single subject: `Organic Chemistry`.** Together with `Molecular Biology` (`15`), `High-energy particle physics` (`14`), and `Inorganic Chemistry` (`1`), **`51.5%` (`102 / 198`) is `GPQA-Arcane`** — specialized nomenclature, pathway recall, and named-reagent exceptions that cannot be derived from first principles.
- The other **`48.5%` (`96 / 198`) is `GPQA-Transferable`** (*Quantum Mechanics, General Physics, General Chemistry [thermodynamics/kinetics/equilibrium], Astrophysics, Relativistic Mechanics, Electromagnetism & Photonics, Genetics, Optics & Acoustics, Condensed Matter Physics*), where compact laws derive the answer.

When RL post-training rewards every extra `+0.5%` on arcane reagent recall, the model learns one superstitious rule: **never put the chalk down** — rummage through memory for 5,000–7,000 tokens (`5.6×` longer than Transferable GPQA and `9.0×` longer than Quantum Mechanics, where `SC1` hits `25 / 25 = 100%` in `601` median tokens!). Worse, that thin late-layer stopping anxiety leaks into everyday software engineering, where all facts and `pytest` checks sit right on the workbench.

Because the capability is already inside the base `552B` model (`deepseek-ai/DeepSeek-V4.1-Flash-1017`) and only a thin post-training stopping threshold is getting in the way:
1. **Freeze `80%` of the 40-layer network (`L0–29` and `L38–39`) completely untouched** — preserving every Engram and routed-expert memory table.
2. **Attach a pure single-pass rank-`32` LoRA (`17,391,616` params = `0.003%` of `552B`) to just `8` late layers (`L30–37`)** — zero recurrent layer looping (`--control`), zero Stage-2 DPO, zero speculative-drafter surgery.
3. **Train for ~90 minutes on a single Apple Silicon Mac on `~300` two-sided "Goldilocks" on-policy trajectories + `25%` Stock retention rows.**

---

## Headline Results (`Simple Candidate 1` / `SC1` vs. Unmodified `Stock`, Native `High` Effort)

| Evaluation Suite (`effort = high`) | Stock `DeepSeek-V4.1-Flash` | **`SC1` (`17.39M`, `1-Pass L30–37`)** | Stock Tokens | **`SC1` Tokens** | Token Reduction & Outcome |
|---|---:|---:|---:|---:|---:|
| **`Agentic19` Multi-File Repo Bugfixes** *(Native `<\|DSML\|>`)* | `16 / 19` (`84.2%`) | **`18 / 19` (`94.7%`, `99.5%` valid tools)** | `10,208` med *(11,083 mean)* | **`8,283` med** *(9,665 mean)* | **`-18.9%` med tok · `-12.8%` total tok (`+10.5 pp`)** |
| **Held-Out CLI & Agent Workflows** *(`16` tasks)* | `16 / 16` (`100.0%`) | **`16 / 16` (`100.0%`, `0` causal violations)** | `1,615` med *(1,984 mean)* | **`1,447` med** *(1,463 mean)* | **`-26.2%` mean tok · `0` causal-batch errors** |
| **`LiveCodeBench v6` `hard20_disjoint`** *(`64k` uncapped)* | `16 / 20` (`80.0%`, `2` caps) | **`18 / 20` (`90.0%`, `0` caps, `5/5` LC Hard)** | `13,209` med *(18,618 mean)* | **`11,534` med** *(14,469 mean)* | **`+10.0 pp` · `-22.3%` mean / `-12.7%` med tok** |
| **`LiveCodeBench v6` Full `lcb53`** *(`45` Hard + `8` Med, `64k`)* | `47 / 53` (`88.7%`) | **`47 / 53` (`88.7%`, `14/14` LeetCode)** | `16,413` med *(18,122 mean)* | **`13,975` med** *(16,612 mean)* | **Tied `88.7%` · `-14.9%` med / `-8.3%` mean tok** |
| **`GroundedFaith-Hard24`** *(Adversarial Context, Think)* | `23 / 24` (`95.8%`, `1` halluc.) | **`24 / 24` (`100.0%`, `0` halluc.)** | `414` mean | **`430` mean** | **`0` hallucinations (`100.0%`)** |
| **`GPQA Diamond` Aggregate** *(`198` Qs, paired `temp=1.0`, `64k`)* | `181 / 198` (`91.4%`) | **`181 / 198` (`91.4%`)** | `2,494` med *(6,751 mean)* | **`1,837` med** *(6,497 mean)* | **Exact `181/198` tie · `-26.3%` med tok** |
| **Single-Stream Decode Speed** *(Official qualification suite)* | `1.00×` ref | **`~1.00×` Stock** | — | — | **Zero per-token throughput penalty** |

### Inside `GPQA Diamond` (Paired `Stock` vs. `SC1` by Official Rein et al. `Subdomain`, Zero Hand-Picked Questions)

| Official `GPQA Diamond` Cohort | Questions (`%` of Exam) | Stock Score | **`SC1` Score** | Stock Median Tokens | **`SC1` Median Tokens** | Token Delta & Ratio |
|---|---:|---:|---:|---:|---:|---:|
| **`GPQA-Transferable` (9 First-Principles Subdomains)** | **`96` (`48.5%`)** | `91 / 96` (`94.8%`) | **`89 / 96` (`92.7%`)** | `1,055` tok | **`964` tok** | **`-8.6%` med tok · `1.0×` baseline** |
| ↳ *Quantum Mechanics (Linear Operators / Eigenvalues)* | `25` (`12.6%`) | `25 / 25` (`100.0%`) | **`25 / 25` (`100.0%`)** | `693` tok | **`601` tok** | **`-13.3%` med tok (`100%` on both)** |
| **`GPQA-Arcane` (4 Pathway / Nomenclature Subdomains)** | **`102` (`51.5%`)** | `90 / 102` (`88.2%`) | **`92 / 102` (`90.2%`)** | `5,213` tok | **`4,065` tok** | **`-22.0%` med tok (`4.2×–4.9×` Transferable)** |
| ↳ *Organic Chemistry Alone (Named-Reagent Synthesis)* | `72` (`36.4%`) | `61 / 72` (`84.7%`) | **`63 / 72` (`87.5%`)** | **`7,174` tok** *(`6.8×`)* | **`5,407` tok** *(`5.6×`)* | **`-24.6%` med tok (`6.8×–10.4×` longer on Stock!)** |
| **All `GPQA Diamond`** | **`198` (`100%`)** | `181 / 198` (`91.4%`) | **`181 / 198` (`91.4%`)** | `2,494` med *(6,751 mean)* | **`1,837` med** *(6,497 mean)* | **Exact `181/198` tie · `-26.3%` med tok** |

---

## Phase II (`SC5`): The 24-Rollout Optimal Trace-Length Database

Blindly selecting the shortest passing rollout (`L_(1)`) works cleanly when a task passes `24 / 24` times (`-59.2%` median `<think>` compression, `6.49×` median max-to-optimal spread across our first `66` 24-rollout tasks), **but fails on hard tasks where the model has a non-zero error rate**.

Comparing natural-stop `PASS` vs. `FAIL` `<think>` lengths on the **exact same prompt** (`data/same_question_pass_vs_fail_receipts.json`) uncovers **two opposite failure regimes**:
1. **The Under-Thinking Floor (`PASS > FAIL`):** On multi-constraint algorithmic and multi-file repository problems, failed attempts are **shorter** than passing attempts (`4 / 5` mixed `LiveCodeBench v6` Hard problems pass at up to **`2.47×` longer `<think>`**, e.g., `arc192_d` `15,662t` PASS vs. `6,348t` FAIL and `abc398_f` `3,414t` PASS vs. `1,600t` FAIL; `3 / 3` paired Pure-Stock seeds on `TripletBench` `systemd` debugging; `3 / 3` hardest `Agentic19` repositories; and `64 / 75 = 85.3%` mixed questions on an over-compressed `571t` adapter on `GPQA Diamond`). Every non-trivial problem has a minimum load-bearing reasoning floor `L_floor(Q)`.
2. **The Destructive Over-Thinking Spiral (`PASS < FAIL`):** On mastered or trick problems (`consistent_hash_ring` `8,697t` PASS vs. `19,305t` FAIL; Pure-Stock `GPQA Diamond` `181` PASS `2,199t` median vs. `17` FAIL `19,567t` median), short reasoning succeeds reliably while failures concentrate in `2×–9×` longer self-doubt loops.

*(Why Jason Titus's original filter held up so well: Jason's original `mlx-stq-trainer` recipe — enforcing a disciplined `8k–28k` `max_tokens` ceiling + strict unit-test verification without chasing shortest-of-N extremes — already carried an implicit two-sided balance: the ceiling pruned runaway right-tail spirals while unit-test verification without minimum-chasing left hard tasks at their natural passing depth above `L_floor(Q)`. Our 24-rollout database makes that implicit two-sided discipline explicit per task.)*

To turn single-draw two-sided filtering into a measured per-question law, **`scripts/exam_reflex_generator.py`** and **`scripts/optimal_trace_length_db.py`** sample `M = 24` uncapped-turn Pure-Stock rollouts (`effort = 75`, `temperature = 1.0`, `drop_thinking = False`), record `Q1..Q4` accuracy-by-length quartiles for **both passing and failing traces**, and select by empirical regime:
- **`mastered_pure_reflex` (`24 / 24` pass):** Select **`#1` shortest (`0th` percentile)** (`max/selected >= 1.75×`, `>= 150t` or `>= 40%` saved vs. median).
- **`overthinking_spiral` (`10–23 / 24` pass, `FAIL > PASS`, `Q1_acc >= 80%`):** Select the **short reliable end (`5th–12th` percentile)**.
- **`underthinking_floor` (`10–23 / 24` pass, `FAIL <= PASS` or `Q1_acc < 80%`):** Select **above `L_floor(Q)` (`35th–60th` percentile inside the peak-accuracy window, capped below `#24` runaway outliers)** — teaching the adapter to think *longer* where rushing fails while still pruning runaway tail spirals, bounded by a dynamic **`70% / 30%` mastered-vs-struggle bucket stratum cap** and **Sequential Beta-Binomial Futility Early-Quit** (`0/4`, `<=1/7`, `<=2/10`, `<=3/13`, `<=5/16`).

```bash
# Analyze the shipped 66-task 24-rollout Optimal Trace-Length Database seed:
python3 scripts/optimal_trace_length_db.py --analyze data/optimal_trace_length_db_v1_seed.jsonl

# Run built-in regime-selection & staged 24-try generator unit tests:
python3 scripts/optimal_trace_length_db.py --self-test
python3 scripts/exam_reflex_generator.py --self-test
```

---

## Phase III (`ERC1` on `1214`): `TinyERC1` Pilot & The `NanoERC1` / `PicoERC1` Pipeline

When `deepseek-ai/DeepSeek-V4.1-Flash-1214` arrived, `338` fresh 24-rollout distributions (`data/erc1_1214_optimal_trace_length_db.jsonl`) revealed a sharp split relative to `1017`: single-turn code and math compressed cleanly (`-55.3%` and `-24.6%` median `<think>`), whereas multi-file repositories dropped their shortest-pass floor by `-67.9%` (`710t → 228t` via native `0`-token tool reflexes) while leaving their right-hand overthinking tail intact — **doubling intra-question spread from `7.26×` to `17.99×` (`80.15×` at p90)**.

Using our two-rule trace selector (**Rule 1:** 5-bar left-edge green → `#1` shortest clean pass; **Rule 2:** left-edge failure → interior of first `>= 4`-pass safe plateau), we trained **`TinyERC1`** (`checkpoints/tiny-erc1`, `17,391,616` params, `L30–37` `r = 32` single-pass LoRA, `72` WSD+cooldown steps on our first `180` 24-rollout winners + `60` Direct retention rows):

| Held-Out Suite (`effort = high`) | Stock `DeepSeek-V4.1-Flash-1214` | **`TinyERC1` (`17.39M`, `T180` Pilot)** | Stock `1214` Avg *(Med)* Tokens | **`TinyERC1` Avg *(Med)* Tokens** | Delta & Outcome |
|---|---:|---:|---:|---:|---|
| **`Agentic19` Multi-File Repo Bugfix** | `16 / 19` (`84.2%`) | **`18 / 19` (`94.7%`, `19/19` clean)** | `8,848` *(`8,165`)* | **`7,291` *(`5,266`)* ** | **`+10.5 pp` · `-17.6%` avg / `-35.5%` med tok · `0` tool errors** |
| **`DSH + Hermes 16` Tool Workflows** | `16 / 16` (`100.0%`) | **`16 / 16` (`100.0%`)** | `1,358` | `1,408` | `+3.7%` avg tok (`100%` pass, `0` causal-batch errors) |
| **`GroundedFaith-Hard24` (`Think`)** | `24 / 24` (`100.0%`) | **`24 / 24` (`100.0%`)** | `302` | **`287`** | **`-5.0%` avg tok · `0` hallucinations** |
| **`GroundedFaith-Hard24` (`Direct`)** | `21 / 24` (`87.5%`) | **`21 / 24` (`87.5%`)** | `48` | **`48`** | **`0.0%` drift** (Direct mode bit-level stable) |
| **`LiveCodeBench v6` `hard20_disjoint`** | `18 / 20` (`90.0%`) | **`17 / 20` (`85.0%`, `5/5` LC Hard)** | `7,846` *(`5,079`)* | `9,441` *(`3,731`)* | **`-26.5%` med tok · `0` caps · `20.9k` & `25.5k` deep search intact** |

**Next in the `ERC1` Pipeline:** Scaling from `180 → 900` 24-rollout tasks across all 5 cross-pollinating domains (`mt_multifile_repos`, `mt_tool_workflows`, `mt_solidcraft_cad`, `st_comp_code`, `st_comp_math`) with `<= 32k` deep-search single-turn retention anchors, followed by **`NanoERC1`** (`8.70M`, `r = 16`, `L30–37`) and **`PicoERC1`** (`4.35M`, `r = 8`, `L30–37`).

---

## Repository Contents

```text
ExamReflex/
├── checkpoints/
│   ├── simple-candidate-1/                      # Verified SC1 17.39M 1-Pass LoRA for 1017 (L30-37, r=32)
│   └── tiny-erc1/                               # Verified TinyERC1 17.39M 1-Pass LoRA for 1214 (T180 Pilot)
├── data/
│   ├── erc1_1214_optimal_trace_length_db.jsonl  # 338-task 24-rollout 1214 Optimal Trace-Length Database
│   ├── tiny_erc1_t180_train.jsonl.gz            # TinyERC1 T180 training set (180 24-try winners + 60 Direct RET)
│   ├── tiny_erc1_t180_conversations.jsonl.gz    # 180 human-readable OpenAI messages+tools TinyERC1 traces
│   ├── optimal_trace_length_db_v1_seed.jsonl    # 66-task 24-rollout 1017 Q1..Q4 Optimal Trace-Length DB seed
│   ├── same_question_pass_vs_fail_receipts.json # Same-prompt PASS vs. FAIL length forensics across 2 regimes
│   ├── gpqa_transferable_vs_arcane.json         # Pre-registered 198-Q Rein et al. Subdomain split (SHA-256: e744fec2...)
│   ├── sc1_goldilocks300_train.jsonl.gz         # SC1 training set (300 Goldilocks + 96 Stock retention rows)
│   ├── sc2_pure_stock_train.jsonl.gz            # SC2 100% Pure-Stock @ temp=1.0 training set (304 Goldilocks + 96 ret)
│   ├── sc2_multiturn_conversations.jsonl.gz     # 59 human-readable OpenAI messages+tools Pure-Stock Goldilocks traces
│   └── manifests/                               # Dataset provenance & two-sided filter rejection counts
├── receipts/
│   ├── stock_1214/                              # Unmodified DeepSeek-V4.1-Flash-1214 Simple Evals scorecard
│   ├── tiny_erc1_1214/                          # TinyERC1 (T180 Pilot) Simple Evals & 72-step training receipts
│   └── sc1_1pass/                               # SC1 scorecard, 288-step MLX loss curve & 198-Q GPQA outcomes
└── scripts/
    ├── optimal_trace_length_db.py               # 24-rollout Q1..Q4 quartile, L_floor(Q) & 3-regime optimal selector
    ├── exam_reflex_generator.py                 # Uncapped-turn staged 24-try Pure-Stock generator & DB builder
    ├── filter_goldilocks.py                     # Step 2: Two-sided Goldilocks band & multi-turn empty-think guard
    ├── decontam_13gram.py                       # Step 3: Exact 13-gram benchmark decontamination filter
    ├── train_exam_reflex_lora.py                # Step 4: 1-command single-pass L30-37 r=32 trainer & exporter
    ├── score_gpqa_transferable_vs_arcane.py     # Step 5: Deterministic 9-vs-4 Subdomain partitioner & bootstrap scorer
    ├── eval_gpqa_diamond.py                     # Live OpenAI-endpoint GPQA Diamond evaluator (effort=high, temp=1.0)
    └── verify_repo_hygiene.py                   # Automated SHA-256, dataset audit, hygiene & self-test runner
```

---

## Quickstart: Audit Everything in 5 Seconds (Zero Dependencies)

Using only the Python 3.10+ standard library, verify all checkpoint SHA-256 digests, audit all shipped datasets, run every script's built-in unit tests, and recompute `SC1`'s `GPQA Transferable` vs. `GPQA Arcane` table directly from the 198 per-question outcomes:

```bash
git clone https://github.com/JordiPosthumus/ExamReflex.git
cd ExamReflex

# 1. Run full SHA-256, dataset audit & self-test suite:
python3 scripts/verify_repo_hygiene.py

# 2. Recompute paired Stock & SC1 GPQA Transferable (96 Q) vs. GPQA Arcane (102 Q) bootstrap tables:
python3 scripts/score_gpqa_transferable_vs_arcane.py \
  --outcomes receipts/stock_t1/gpqa_diamond_outcomes.jsonl \
             receipts/sc1_1pass/gpqa_diamond_outcomes.jsonl
```

---

## Retracing the Full 5-Step Recipe From Scratch

### Prerequisites
- **[`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer)** (with [PR #11](https://github.com/jasontitus/mlx-stq-trainer/pull/11) for single-pass `--control` `StemHostCache` and multi-turn `--stop-ce-mask-below` renormalization) for training on Apple Silicon.
- **[`beamivalice/sushi`](https://github.com/beamivalice/sushi)** (Apple Silicon Mac) or **`vLLM`** / **[`jasontitus/dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval)** (CUDA GPUs) for inference & evaluation.

### 1. Filter On-Policy Stock Rollouts With the Two-Sided Goldilocks Band
Sample `4–8` rollouts per mechanically verified task (`pytest`, tool-call DAG validator, geometry/physics script, exact math) from unmodified `DeepSeek-V4.1-Flash` at `temperature = 1.0`, `effort = 75` (`"high"`), preserving `reasoning_content` across every tool turn (`drop_thinking = False`), then filter both tails:

```bash
# Audit our shipped 100% Pure-Stock @ temp=1.0 multi-turn conversations or filter your own JSONL:
python3 scripts/filter_goldilocks.py --audit data/sc2_multiturn_conversations.jsonl.gz
python3 scripts/filter_goldilocks.py --in my_stock_rollouts.jsonl --out my_goldilocks.jsonl
```

- **Single-turn band:** `220 <= think_tokens <= 3,600`
- **Multi-turn band:** `peak_turn >= 90`, `110 <= total_think_tokens <= 4,500`, and **zero** `0`-token `<think></think>` turns on tool calls.

### 2. Enforce `0` 13-Gram Overlap Against All Evaluation Suites

```bash
python3 scripts/decontam_13gram.py \
  --candidates my_goldilocks.jsonl \
  --bench bench_cache/gpqa_diamond.csv path/to/lcb_test6.jsonl \
  --out my_goldilocks.clean.jsonl
```

### 3. Train the `17.39M` Pure Single-Pass `L30–37` LoRA (`~90` Minutes on One Mac)
Precompute `Boundary-20` hidden states for your clean rows once using `mlx-stq-trainer/tools/prefix/mxfp4_b20_produce.py`, then train only `L30–37` (`--core 30-35 --coda-lora-layers 2`, `r = 32`, `scale = 2.0`, `--control`, `--stop-ce-mask-below 15`, `--ret-frac 0.25`, `--lam-kl 0.30`):

```bash
# Preview the exact mlx-stq-trainer command:
python3 scripts/train_exam_reflex_lora.py --dry-run \
  --trainer-dir ../mlx-stq-trainer \
  --pack /path/to/stq-model \
  --entries /path/to/b20_entries

# Run training + best-checkpoint selection + sushi/vLLM export:
python3 scripts/train_exam_reflex_lora.py \
  --trainer-dir ../mlx-stq-trainer \
  --pack /path/to/stq-model \
  --entries /path/to/b20_entries \
  --rows data/sc2_pure_stock_train.jsonl.gz
```

### 4. Serve `checkpoints/simple-candidate-1` & Run Evaluations
Point `sushi` (`--loop checkpoints/simple-candidate-1`) or `vLLM` (`dsv41_loop` / `spark-ds41f` in single-pass control mode) at `checkpoints/simple-candidate-1`, then run [`dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval) (`lcb_eval.py`, `agentic_tool_eval.py`) and `GPQA Diamond`:

```bash
python3 scripts/eval_gpqa_diamond.py \
  --server http://127.0.0.1:8000 \
  --arm sc1_1pass \
  --concurrency 8
```

---

## Credits & License

- **License:** MIT (`LICENSE`).
- **Upstream Acknowledgements:** Built on **[Jason Titus](https://github.com/jasontitus)**'s [`mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) ([PR #11](https://github.com/jasontitus/mlx-stq-trainer/pull/11)) & [`dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval), **[`beamivalice/sushi`](https://github.com/beamivalice/sushi)**, and **[Christopher Owen](https://github.com/christopherowen)**'s `spark-ds41f`.
