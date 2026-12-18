# ExamReflex — Un-Training the Benchmaxed Exam Reflex

Open-source weights, datasets, pre-registered `GPQA Transferable` vs. `GPQA Arcane` partition, 24-Rollout Optimal Trace-Length Database, and reproduction scripts accompanying our research series on [`jordisblog.com`](https://jordisblog.com).

> [!NOTE]
> **Navigating the Chain of Exploration (`Stages 2 & 3` — Active Repository)**
>
> 1. **Stage 1 — Recurrent-Depth Loop SFT & Stage-2 DPO (`AC-5` → `AC-7.1`):** [`dsv41-loop-train`](https://github.com/JordiPosthumus/dsv41-loop-train) & [`spark-ds41f-loop-data`](https://github.com/JordiPosthumus/spark-ds41f-loop-data) — our initial recurrent-depth loop adapters and datasets building on Jason Titus's `mlx-stq-trainer` and Christopher Owen's `spark-ds41f` PR #1357.
> 2. **Stage 2 — Causal Single-Pass Falsification & `GPQA` Exam-Reflex Split (`SC1` / `SC2`, *below*):** Proving a pure single-pass `17.39M`-parameter `L30–37` LoRA (`80%` frozen, zero loop, zero DPO) matches or beats the `31M–63M` looped stacks.
> 3. **Stage 3 — The 24-Rollout Optimal Trace-Length Database (`SC5`, *Phase II below*):** Replacing global shortest-of-N selection with empirical per-task `PASS`-vs-`FAIL` reasoning floors (`mastered_pure_reflex`, `overthinking_spiral`, `underthinking_floor`), plus `SC5-Dawn-Pilot` (`39`-row single-pass sanity check: `16/19` `Agentic19`, `16/16` `DSH + Hermes` @ `-14.8%` tokens, `17/20` `LCB v6 Hard-20` with `5/5` LeetCode Hard).
> 4. **Stage 4 — `TinyERC1` on `DeepSeek-V4.1-Flash-1214` & Native `spark-ds41f` `"ultra"` Bundle (*Phase III below*):** Rebasing onto `DeepSeek-V4.1-Flash-1214` across **`1,091` 24-rollout distributions** (`data/erc1_1214_optimal_trace_length_db.jsonl`) with our 5-Bar Left-Edge + 4-Pass Safe Plateau selector, single-pass stratified Cosine training (`720` SUP + `240` Stock RET), and `K2` interior `<think>` + tail Teacher-KL retention anchoring. Ships the official flat native `spark-ds41f` `"ultra"` checkpoint (`checkpoints/tiny-erc1-clean720`, plus archived developmental WSD ablations `checkpoints/tiny-erc1` and `checkpoints/tiny-erc1-t360`) alongside a **1-command from-scratch reproduction kit** for both **DGX Spark GB10 CUDA (`PyTorch Boundary-30`)** and **Apple Silicon (`MLX Boundary-20`)**.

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

## Phase III (`TinyERC1` / `"Ultra"` on `1214`): Native `spark-ds41f` Adapter & `1,091`-Task Database

Scaling onto `deepseek-ai/DeepSeek-V4.1-Flash-1214` across **`1,091` 24-rollout distributions** (`data/erc1_1214_optimal_trace_length_db.jsonl`, `913` accepted SFT tasks across `mt_multifile_repos`, `mt_tool_workflows`, `mt_solidcraft_cad`, `st_comp_code`, `st_comp_math`, and `st_classic_lit`, `-55.5%` median `<think>` compression, `4.91×` median spread) revealed two critical laws:
- **Closed-loop vs. open-loop target selection:** Closed-loop multi-turn tool & CAD tasks benefit from shortest eligible plateau selection (`<= 4,500t` per turn, `0` tool errors), whereas open-loop single-turn competitive code & olympiad math preserve internal counterexample falsification when selected at `p30` (`30th` percentile of clean passes) and paired with `K2` independently normalized tail (`128`-tok, weight `1.0`) + evenly-strided interior `<think>` (`192`-tok, weight `0.50`) Teacher-KL retention rows (`--lam-kl 0.25`).
- **Why we retrained cleanly from scratch (`TinyERC1` = `Clean-720`):** Our initial streaming `WSD` (`Warmup–Stable–Decay`) experiments (`T180`, `T360`, and an over-stepped `T540` at `||BA||_F = 0.345`) taught us that chronological streaming tranches skew difficulty across training steps and that the downstream displacement sweet spot sits at `||BA||_F ≈ 0.26–0.28`. Retraining **`TinyERC1`** cleanly from zero in a single stratified `240`-step Cosine pass (`720` Latin-square stratified SUP + `240` Stock `1214` RET = `960` rows, `seed = 20261217`, landing on `||BA||_F = 0.2802` and held-out `val_ruler_45` `ΔNLL = -0.00333`) matched `T360` to the decimal place on 475 matched `GPQA Diamond` rollouts (`92.63%` vs. `92.63%`, `10W / 10L`) while delivering full 1-command from-scratch reproducibility.

**`TinyERC1`** (`checkpoints/tiny-erc1-clean720`, Hugging Face [`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC1`](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC1) @ `90d5ec3fccc37538a81ef84ca7a8e293e1696e21`, `adapter_sha256: 799ae05da3b626ad55a54be191968a31d9652f2a49daaa9d89803d37bde334f3`) uses the **`17.39M` control-equivalent (`17.10M` active LoRA)** single-pass `L30–37` architecture (`r = 32`, `lora_alpha = 64.0`, `scale = 2.0`, `L0–29` & `L38–39` `100%` frozen) and loads directly into **[`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)** (`candidate-86` `"deepseek-v4.1-flash-ultra"` & `candidate-85+` native TileLang `"lora"` block, `0-ULP` Stock isolation, `~1.00×` per-token decode parity):

| Evaluation Suite (`effort = 75`) | Stock `DeepSeek-V4.1-Flash-1214` | **`TinyERC1` (`checkpoints/tiny-erc1-clean720`)** | *Early WSD Ablations (`T180` / `T360`)* | Outcome (`TinyERC1` vs. Stock `1214`) |
|---|---:|---:|---:|---:|
| **`GPQA Diamond` 4-Epoch Paired** *(`792 / 792` Qs, `T=1.0`)* | `89.65% ± 1.83%` (`3,852t` mean) | **`92.05% ± 1.71%` (`3,772t` mean)** | *`T360`: `92.63%` @ `475/792` (tied `440` vs `440`)* | **`+2.40 pp` (`p = 0.0043`, `30W / 11L`, `175` vs `162` `4/4` Qs)** |
| **`LiveCodeBench v6` `hard20_disjoint`** *(`4` seeds `= 80` Qs, `64k`, `T=1.0`)* | `18 / 20` (`5,079t` med, Seed 42) | **`68 / 80` (`85.0%`, `4,469.5t` med, `20/20` LC Hard)** | *`T180`: `17/20` · `T360`: `18/20` (`6,156t` med)* | **`100%` LeetCode Hard (`5/5` × 4 seeds) · `-12.0%` med tok · `16/20` `4/4`** |
| **`Agentic19` Multi-File Repo Bugfix** *(Med Tok)* | `16 / 19` (`8,165t` med, `1` tool err) | **`16 / 19` (`5,489t` med, `0` tool err)** | *`T180`: `18/19` · `T360`: `17/19` (`5,092t` med)* | **`-32.8%` med / `-19.9%` mean tok · `100%` valid tools** |
| **`DSH + Hermes 16` Tool Workflows** *(Mean Tok)* | `16 / 16` (`1,358t` mean) | **`16 / 16` (`1,032t` mean)** | *`T180`: `16/16` · `T360`: `16/16` (`1,018t`)* | **`100%` pass · `-24.0%` tokens · `0.81×` completion time** |
| **`GroundedFaith-Hard24` (`Think`)** *(Mean Tok)* | `24 / 24` (`302t` mean) | **`24 / 24` (`245t` mean)** | *`T180`: `24/24` · `T360`: `24/24` (`242t`)* | **`0` hallucinations · `-18.9%` tokens · `0.71×` completion time** |
| **`GroundedFaith-Hard24` (`Direct`)** *(Mean Tok)* | `21 / 24` (`48.1t` mean) | **`21 / 24` (`48.0t` mean)** | *`T180`: `21/24` · `T360`: `21/24` (`47.9t`)* | **`0.0%` Direct-mode drift** |

### 4-Epoch Paired `GPQA Diamond` Breakdown (`792 / 792` Samples @ `effort = 75`, `temp = 1.0`)

Across `4` complete independent epochs (`198 questions × 4 = 792` paired samples with identical per-(question, epoch) option permutations and `0` science questions in training), **`TinyERC1` lifts `GPQA Diamond` by `+2.40 pp` (`95% CI: [+1.14, +3.79] pp`, exact two-sided McNemar `p = 0.0043`, `30` wins vs. `11` losses)**:

| Official `GPQA Diamond` Cohort (`4` Epochs) | Rollouts (`4 × Q`) | Stock `1214` | **`TinyERC1` (`Clean-720`)** | Delta vs. Stock `1214` | Mean / Median Tokens (`TinyERC1` vs. Stock) |
|---|---:|---:|---:|---:|---:|
| **`GPQA-Transferable` (9 First-Principles Subdomains)** | **`384` (`4 × 96`)** | `354 / 384` (`92.19%`) | **`356 / 384` (`92.71%`)** | **`+0.52 pp`** | `2,172t` / `788t` *(vs. `2,236t` / `717t`)* |
| ↳ *Quantum Mechanics Alone* | `100` (`4 × 25`) | `98 / 100` (`98.00%`) | **`100 / 100` (`100.00%`)** | **`+2.00 pp` (`100%`)** | **`512.5t` med** *(vs. `522.5t` med)* |
| **`GPQA-Arcane` (4 Pathway / Nomenclature Subdomains)** | **`408` (`4 × 102`)** | `356 / 408` (`87.25%`) | **`373 / 408` (`91.42%`)** | **`+4.17 pp` (`+17` wins)** | `5,278t` / `2,922.5t` *(vs. `5,374t` / `2,997t`)* |
| ↳ *Organic Chemistry Alone* | `292` (`4 × 73`) | `253 / 292` (`86.64%`) | **`265 / 292` (`90.75%`)** | **`+4.11 pp` (`+12` wins)** | `6,252t` / `3,503.5t` *(vs. `6,344t` / `3,499t`)* |
| **All `GPQA Diamond` (`4` Complete Epochs)** | **`792` (`4 × 198`)** | `710 / 792` (`89.65%`) | **`729 / 792` (`92.05%`)** | **`+2.40 pp` (`p = 0.0043`)** | **`3,772t` mean (`-2.1%`) · `175` vs. `162` `4/4` Qs** |

---

## Repository Contents

```text
ExamReflex/
├── checkpoints/
│   ├── tiny-erc1-clean720/                      # Native spark-ds41f L30-37 r=32 LoRA (240-step Cosine, sha256: 799ae05d...)
│   ├── tiny-erc1-t360/                          # Native spark-ds41f L30-37 r=32 LoRA (132-step WSD, sha256: a1827fb4...)
│   ├── tiny-erc1/                               # Split sushi/MLX 1-Pass LoRA for 1214 (T180 Pilot)
│   └── simple-candidate-1/                      # Split sushi/MLX 1-Pass LoRA for 1017 (SC1)
├── data/
│   ├── clean720_1214_train.jsonl.gz             # Clean-720 1214 training set (720 stratified SUP + 240 Stock 1214 RET)
│   ├── t360_1214_train.jsonl.gz                 # T360 1214 WSD training set (360 SUP + 120 Stock 1214 RET)
│   ├── val_ruler_45_1214.jsonl.gz               # Immutable 45-task held-out validation ruler for 1214
│   ├── erc1_1214_optimal_trace_length_db.jsonl  # 1,091-task 24-rollout 1214 Optimal Trace-Length Database
│   ├── tiny_erc1_t180_train.jsonl.gz            # TinyERC1 T180 training set (180 24-try winners + 60 Direct RET)
│   ├── tiny_erc1_t180_conversations.jsonl.gz    # 180 human-readable OpenAI messages+tools TinyERC1 traces
│   ├── optimal_trace_length_db_v1_seed.jsonl    # 66-task 24-rollout 1017 Q1..Q4 Optimal Trace-Length DB seed
│   ├── same_question_pass_vs_fail_receipts.json # Same-prompt PASS vs. FAIL length forensics across 2 regimes
│   ├── gpqa_transferable_vs_arcane.json         # Pre-registered 198-Q Rein et al. Subdomain split (SHA-256: e744fec2...)
│   ├── sc1_goldilocks300_train.jsonl.gz         # SC1 training set (300 Goldilocks + 96 Stock retention rows)
│   ├── sc2_pure_stock_train.jsonl.gz            # SC2 100% Pure-Stock @ temp=1.0 training set (304 Goldilocks + 96 ret)
│   ├── sc2_multiturn_conversations.jsonl.gz     # 59 human-readable OpenAI messages+tools Pure-Stock Goldilocks traces
│   └── manifests/
│       ├── clean720_1214_manifest.json          # Clean-720 SHA-256 digests, stratification & 6-suite 13-gram seal
│       ├── t360_1214_manifest.json              # T360 SHA-256 digests, tranche provenance & 6-suite 13-gram seal
│       ├── sc1_goldilocks300_manifest.json      # SC1 provenance & filter rejection counts
│       └── sc2_pure_stock_manifest.json         # SC2 Pure-Stock provenance & filter rejection counts
├── receipts/
│   ├── stock_1214/                              # Unmodified DeepSeek-V4.1-Flash-1214 Simple Evals scorecard
│   ├── tiny_erc1_clean720_1214/                 # Clean-720 val_ruler_45 loss curve & SHA-256 training receipt
│   ├── tiny_erc1_t360_1214/                     # T360 WSD trunk + cooldown val_ruler_45 training receipt
│   ├── tiny_erc1_1214/                          # TinyERC1 (T180 Pilot) Simple Evals & 72-step training receipts
│   ├── stock_t1/                                # Unmodified 1017 GPQA Diamond outcomes
│   └── sc1_1pass/                               # SC1 scorecard, 288-step MLX loss curve & 198-Q GPQA outcomes
└── scripts/
    ├── reproduce_from_scratch.py                # 1-command end-to-end driver (SHA-256 + 13-gram + CUDA/MLX + verify)
    ├── train_exam_reflex_pytorch.py             # Self-contained PyTorch / CUDA (DGX Spark GB10) Boundary-30 trainer
    ├── train_exam_reflex_lora.py                # Apple Silicon MLX Boundary-20 single-pass trainer + native exporter
    ├── export_spark_ds41f_lora.py               # Split core/coda or PyTorch LoRA -> spark-ds41f flat bundle converter
    ├── optimal_trace_length_db.py               # 24-rollout Q1..Q4 quartile, L_floor(Q) & 3-regime optimal selector
    ├── exam_reflex_generator.py                 # Uncapped-turn staged 24-try Pure-Stock generator & DB builder
    ├── filter_goldilocks.py                     # Two-sided Goldilocks band & multi-turn empty-think guard
    ├── decontam_13gram.py                       # Exact 13-gram benchmark decontamination filter & verifier
    ├── score_gpqa_transferable_vs_arcane.py     # Deterministic 9-vs-4 Subdomain partitioner & bootstrap scorer
    ├── eval_gpqa_diamond.py                     # Live OpenAI-endpoint GPQA Diamond evaluator (effort=high, temp=1.0)
    └── verify_repo_hygiene.py                   # Automated SHA-256, dataset audit, hygiene & 10-script self-test suite
```

---

## Quickstart: Audit Everything in 5 Seconds

Verify all 4 checkpoint bundles, audit all `1214` and `1017` dataset SHA-256 digests and 6-suite 13-gram decontamination seals, run all 10 scripts' built-in `--self-test` suites (including a 2-step synthetic `Boundary-30` autograd + `spark-ds41f` export parity test), and recompute the `GPQA Transferable` vs. `GPQA Arcane` bootstrap tables:

```bash
git clone https://github.com/JordiPosthumus/ExamReflex.git
cd ExamReflex

# 1. Run full repository hygiene, safetensors SHA-256, dataset audit & 10-script self-test suite:
python3 scripts/verify_repo_hygiene.py

# 2. Verify Clean-720 & T360 manifests, train/val disjointness & shipped spark-ds41f bundles:
python3 scripts/reproduce_from_scratch.py --verify-only --preset clean720-1214
python3 scripts/reproduce_from_scratch.py --verify-only --preset t360-1214

# 3. Recompute paired Stock & SC1 GPQA Transferable (96 Q) vs. GPQA Arcane (102 Q) bootstrap tables:
python3 scripts/score_gpqa_transferable_vs_arcane.py \
  --outcomes receipts/stock_t1/gpqa_diamond_outcomes.jsonl \
             receipts/sc1_1pass/gpqa_diamond_outcomes.jsonl
```

---

## 1-Command Reproduction From Scratch (DGX Spark CUDA & Apple Silicon MLX)

**`TinyERC1`** (`--preset clean720-1214`, default recommended `"ultra"` preset; archived WSD ablation also reproducible via `--preset t360-1214`) can be reproduced end-to-end from the shipped MIT-licensed `DeepSeek-V4.1-Flash-1214` dataset in **one command**, emitting a verified `spark-ds41f` native bundle (`adapter_model.safetensors` + `adapter_config.json`, 80 tensors across `blocks.{30..37}`).

### Shipped `DeepSeek-V4.1-Flash-1214` Datasets & Manifests (`MIT` License)

| Dataset / Manifest File | Rows & Composition | Uncompressed `.jsonl` SHA-256 | 6-Suite `13`-Gram Gate |
|---|---|---|---:|
| `data/clean720_1214_train.jsonl.gz` (`clean720_1214_manifest.json`) | **`960` rows:** `720` Latin-square stratified 24-rollout SUP + `240` Stock `1214` RET (`120` Direct + `120` `effort=75` `<think>`) | `8c08a0dc2458780a...` | **`0` collisions** (`960 / 960` clean) |
| `data/t360_1214_train.jsonl.gz` (`t360_1214_manifest.json`) | **`480` rows:** `360` WSD Tranche 1+2 24-rollout SUP + `120` Stock `1214` RET (`82` Direct + `38` `effort=75` `<think>`) | `c75c1c461cfa3ad1...` *(T1 `6587b1bb...` + T2 `f8792441...`)* | **`0` collisions** (`480 / 480` clean) |
| `data/val_ruler_45_1214.jsonl.gz` | **`45` rows:** Immutable held-out validation ruler (`0` task or sequence overlap with train) | `758a072a5d178363...` | **`0` collisions** (`45 / 45` clean) |
| `data/erc1_1214_optimal_trace_length_db.jsonl` | **`1,091` tasks:** Full 24-rollout `Q1..Q4` accuracy-by-length quartiles & `L_floor(Q)` regime database | `a6a333c7b0571797...` | Verified clean |

*(Verified with `0` 13-gram collisions against `Agentic19` [19], `DSH + Hermes 16` [16], `GPQA Diamond` [198], `HumanEval+` [164], `LiveCodeBench v6` [69], and `MBPP+` [500].)*

### Option A — DGX Spark GB10 / Linux CUDA (`PyTorch Boundary-30` From-Scratch Trainer)

`scripts/train_exam_reflex_pytorch.py` caches frozen `L0–29` `Boundary-30` hidden states + stock `T=1` top-`128` teacher log-probs once, evicts `L0–29` from GPU memory, trains only `L30–37` (`L38–39` frozen, `r = 32`, `alpha = 64.0`, `scale = 2.0`, `3 SUP : 1 RET`, `lr = 7.5e-6`, `K2` interior `<think>` `192`-tok @ `0.50` + `128`-tok tail Teacher-KL @ `0.25`), and writes `adapter_model.safetensors` + `adapter_config.json` directly:

```bash
# Preview the exact Boundary-30 training & export plan (zero GPU required):
python3 scripts/reproduce_from_scratch.py \
  --preset clean720-1214 \
  --backend pytorch-cuda \
  --dry-run

# Run full 1-command from-scratch reproduction on DGX Spark / CUDA Linux:
python3 scripts/reproduce_from_scratch.py \
  --preset clean720-1214 \
  --backend pytorch-cuda \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --b30-cache ./b30_cache \
  --out-dir ./runs/tiny-erc1-clean720-spark

# (Or reproduce the 132-step WSD T360 checkpoint with --preset t360-1214)
```

### Option B — Apple Silicon Mac (`mlx-stq-trainer` `Boundary-20` Single-Pass `--control`)

Using [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) with precomputed `Boundary-20` stems (`--entries`), `scripts/reproduce_from_scratch.py --backend mlx` runs `loop_sft_train.py --control` with the exact audited `Clean-720` (`240`-step cosine, `seed = 20261217`) or `T360` (`132`-step WSD, `seed = 20261214`) settings, selects the best cooled `val_ruler_45` checkpoint, and converts `core/coda` directly into `spark-ds41f`'s flat bundle:

```bash
# Preview the exact mlx-stq-trainer command & post-train spark-ds41f export:
python3 scripts/reproduce_from_scratch.py \
  --preset clean720-1214 \
  --backend mlx \
  --trainer-dir ../mlx-stq-trainer \
  --pack /path/to/stq-model \
  --entries /path/to/b20_entries \
  --dry-run

# Run 1-command MLX training + cooled checkpoint selection + spark-ds41f native export:
python3 scripts/reproduce_from_scratch.py \
  --preset clean720-1214 \
  --backend mlx \
  --trainer-dir ../mlx-stq-trainer \
  --pack /path/to/stq-model \
  --entries /path/to/b20_entries \
  --out-dir ./runs/tiny-erc1-clean720-spark
```

### Serving on `christopherowen/spark-ds41f` (`"deepseek-v4.1-flash-ultra"` & `candidate-85+`)

Use the pinned Hugging Face `"lora"` block (fetched and SHA-256 verified automatically by `bin/spark doctor --download`), or point `"path"` directly at `checkpoints/tiny-erc1-clean720` or your reproduced `--out-dir`:

```json
"lora": {
  "served_model_name": "deepseek-v4.1-flash-ultra",
  "repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC1",
  "revision": "90d5ec3fccc37538a81ef84ca7a8e293e1696e21",
  "sha256": "799ae05da3b626ad55a54be191968a31d9652f2a49daaa9d89803d37bde334f3"
}
```

*(Or for a local checkout: `"lora": { "served_model_name": "deepseek-v4.1-flash-ultra", "path": "{home}/ExamReflex/checkpoints/tiny-erc1-clean720" }`.)*

- **Concurrent Tri-Mode Serving (`0-ULP` Stock Isolation):** `vLLM` serves unmodified `deepseek-v4.1-flash`, `deepseek-v4.1-flash-weightless` (GLP), and `deepseek-v4.1-flash-ultra` (`TinyERC1`) side-by-side in the same mixed batch (`<= 0.10 GiB` extra memory, `~1.00×` per-token throughput parity).
- **Standalone Format Converter & Bundle Validator:** Convert any split `core/coda` export or PyTorch LoRA checkpoint (`F32` or `BF16`) with `python3 scripts/export_spark_ds41f_lora.py <src> <dst>` or validate an existing bundle with `python3 scripts/export_spark_ds41f_lora.py --verify checkpoints/tiny-erc1-clean720`.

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
