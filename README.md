# ExamReflex — `TinyERC1` (`deepseek-v4.1-flash-ultra`) for `DeepSeek-V4.1-Flash-1214`

Open-source weights (`MIT`), **`1,091`-task 24-rollout Optimal Trace-Length Database**, evaluation receipts, and **1-command from-scratch reproduction kit** for **`TinyERC1`** (`served_model_name: "deepseek-v4.1-flash-ultra"`): a surgical **`17.10M`-parameter (`0.0031%` of `552B`) single-pass late-layer (`L30–37`) LoRA** for `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f4`).

- **Hugging Face Weights (`MIT`, native `christopherowen/spark-ds41f` 80-tensor bundle):** [`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC1`](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC1)
  - Pinned 40-hex `revision`: `90d5ec3fccc37538a81ef84ca7a8e293e1696e21`
  - Pinned `adapter_model.safetensors` `sha256` (`checkpoints/tiny-erc1`): `799ae05da3b626ad55a54be191968a31d9652f2a49daaa9d89803d37bde334f3`
- **Serving Runtime:** Loads natively into **[`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)** (`candidate-85+` / `candidate-86` `"lora"` block) with **`0-ULP` bit-identical Stock isolation**, serving unmodified `deepseek-v4.1-flash`, `deepseek-v4.1-flash-weightless` (GLP), and `deepseek-v4.1-flash-ultra` (`TinyERC1`) concurrently in the same mixed batch (`<= 0.10 GiB` extra memory per rank).

---

## 1. What `TinyERC1` Does and Why It Works

`DeepSeek-V4.1-Flash-1214` (`552B` MoE) already possesses strong internal reasoning and tool-use fluency, yet post-training RL exploration leaves a conservative **"never put the chalk down"** verification habit:
- On multi-turn software repositories and CLI tool workflows, unmodified `1214` frequently re-checks already-verified facts across `3,000–16,000`-token loops.
- On unfamiliar graduate science problems where no quick two-line algebraic check exists, late-trace self-doubt routinely talks the model *out* of a valid initial synthesis.

Because the underlying capability is already inside the frozen `552B` backbone and only the late-layer stopping threshold needs calibration:
1. **`80%` Frozen Backbone (`L0–29` and `L38–39` `100%` Untouched):** Preserves every Engram and routed-expert knowledge table without modification.
2. **Pure Single-Pass `L30–37` LoRA (`17,104,896` Active Parameters across `80` Matrices):** Rank `r = 32`, `lora_alpha = 64.0` (`scale = 2.0`), attached strictly to `5` projections (`wq_a`, `wkv`, `wq_b`, `wo_b`, `shared_experts.w2`) across `L30–37` (`17.10M` active LoRA params; `17.39M` when counting `mlx-stq-trainer`'s zeroed single-pass control gate wrappers). Zero recurrent layer looping, zero Stage-2 DPO, zero speculative-drafter surgery.
3. **One Clean Stratified `240`-Step Cosine Pass (`Clean-720`):** Trained 100% on-policy (`effort = 75`, `drop_thinking = False`) on **`960` audited rows** (`720` Latin-square stratified 24-rollout supervision trajectories across multi-file `SWE-smith` repositories, `SolidCraft` / `build123d` 3D CAD assemblies, multi-turn CLI/tool DAGs, competitive programming, olympiad math, and pre-1928 public-domain close reading + `240` Stock `1214` retention rows anchored with `K2` interior `<think>` `192`-tok @ `0.50` + `128`-tok tail Teacher-KL @ `0.25`), landing on Frobenius displacement **`||BA||_F = 0.2802`** and held-out `val_ruler_45` **`ΔNLL = -0.00332`** (`0.403775 → 0.400454`) — with **zero** graduate science questions in training and **zero** 13-gram collisions across all 6 evaluation suites.

---

## 2. Evaluation Scorecard: `TinyERC1` vs. Unmodified Stock `DeepSeek-V4.1-Flash-1214`

### A. Multi-Epoch & Multi-Seed Sampled Benchmarks (`effort = 75`, `temperature = 1.0`, `top_p = 1.0`, `64k` Max Tokens)

| Benchmark (`effort = 75`, `T = 1.0`) | Stock `DeepSeek-V4.1-Flash-1214` | **`TinyERC1` (`checkpoints/tiny-erc1`)** | Accuracy & Token Outcome vs. Stock `1214` |
|---|---:|---:|---|
| **`GPQA Diamond` (`4 Epochs × 198 Q = 792` Paired)** | `89.65% ± 1.83%` (`710 / 792`) · `3,852t` mean / `1,596.5t` med | **`92.05% ± 1.71%` (`729 / 792`) · `3,772t` mean / `1,705.5t` med** | **`+2.40 pp` (`95% CI [+1.14, +3.79]`, McNemar `p = 0.0043`, `30W / 11L`, `175` vs. `162` `4/4` Qs)** |
| **`LiveCodeBench v6` `hard20_disjoint`** | `18 / 20` (`90.0%`, Seed 42) · `5,079.0t` med / `7,845.9t` mean | **`68 / 80` (`85.0%`, 4 Seeds: `17, 16, 18, 17 / 20`) · `4,469.5t` med** | **`20 / 20` (`100%`) LeetCode Hard (`5/5 × 4`) · `16 / 20` solved `4/4` · `0` caps · `-12.0%` med tok** |

### B. Official Rein et al. `GPQA Diamond` Domain & Subdomain Breakdown (`792` Paired Samples @ `effort = 75`, `T = 1.0`)

Grouped strictly by Rein et al.'s unmodified `gpqa_diamond.csv` **`High-level domain`** and **`Subdomain`** columns (`0` science, chemistry, or biology questions in `TinyERC1` training; recomputable via `python3 scripts/score_gpqa_domains.py`):

| Official `GPQA Diamond` Domain / Subdomain | Rollouts (`4 × Q`) | Stock `1214` | **`TinyERC1` (`deepseek-v4.1-flash-ultra`)** | Delta vs. Stock `1214` | Median Tokens (`TinyERC1` vs. Stock) |
|---|---:|---:|---:|---:|---:|
| **`Physics` (`All 8 Subdomains`)** | **`344` (`4 × 86`)** | `328 / 344` (`95.35%`) | **`329 / 344` (`95.64%`)** | **`+0.29 pp` (`+1` net)** | `616.0t` *(vs. `586.5t`)* |
| ↳ *`Quantum Mechanics`* | `100` (`4 × 25`) | `98 / 100` (`98.00%`) | **`100 / 100` (`100.00%`)** | **`+2.00 pp` (`100%`)** | **`512.5t`** *(vs. `522.5t`)* |
| ↳ *`High-energy particle physics`* | `56` (`4 × 14`) | `56 / 56` (`100.00%`) | **`56 / 56` (`100.00%`)** | **`0.00 pp` (`100%`)** | **`456.0t`** *(vs. `500.5t`, `-8.9%`)* |
| ↳ *`Electromagnetism and Photonics`* | `24` (`4 × 6`) | `23 / 24` (`95.83%`) | **`24 / 24` (`100.00%`)** | **`+4.17 pp` (`100%`)** | `483.0t` *(vs. `424.0t`)* |
| **`Chemistry` (`All 3 Subdomains`)** | **`372` (`4 × 93`)** | `323 / 372` (`86.83%`) | **`336 / 372` (`90.32%`)** | **`+3.49 pp` (`+13` net)** | **`3,095.0t`** *(vs. `3,220.0t`)* |
| ↳ *`Organic Chemistry`* | `288` (`4 × 72`) | `249 / 288` (`86.46%`) | **`261 / 288` (`90.62%`)** | **`+4.17 pp` (`+12` net)** | `3,519.0t` *(vs. `3,526.5t`)* |
| ↳ *`Chemistry (general)`* | `80` (`4 × 20`) | `70 / 80` (`87.50%`) | **`71 / 80` (`88.75%`)** | **`+1.25 pp` (`+1` net)** | **`1,506.0t`** *(vs. `1,816.5t`, `-17.1%`)* |
| **`Biology` (`All 2 Subdomains`)** | **`76` (`4 × 19`)** | `59 / 76` (`77.63%`) | **`64 / 76` (`84.21%`)** | **`+6.58 pp` (`+5` net)** | `1,716.0t` *(vs. `1,326.5t`)* |
| ↳ *`Molecular Biology`* | `60` (`4 × 15`) | `47 / 60` (`78.33%`) | **`52 / 60` (`86.67%`)** | **`+8.33 pp` (`+5` net)** | `1,345.0t` *(vs. `1,147.5t`)* |
| **All `GPQA Diamond` (`4` Complete Epochs)** | **`792` (`4 × 198`)** | `710 / 792` (`89.65%`) | **`729 / 792` (`92.05%`)** | **`+2.40 pp` (`p = 0.0043`)** | **`3,772.1t` mean (`-2.1%`) · `175` vs. `162` `4/4` Qs** |

**Why do `Organic Chemistry` (`+4.17 pp`) and `Molecular Biology` (`+8.33 pp`) improve the most without a single science training example?** In closed-form `Physics` (`~616t` median; `Quantum Mechanics` `100 / 100` in `512.5t`, `High-energy particle physics` `56 / 56` in `456.0t`), compact equations and dimensional checks provide a sharp stopping signal. In multi-step reaction-mechanism and molecular-pathway synthesis (`~3,519t` median in `Organic Chemistry`), no two-line equation check exists — so an uncalibrated model frequently second-guesses a correct initial synthesis into `10,000+`-token distractor spirals. Calibrating the late-layer stopping threshold in `L30–37` lets the model commit cleanly once a valid deduction closes.

### C. Deterministic Agentic & Groundedness Benchmarks (`temperature = 0.0`, `effort = 75` for `Think`, `enable_thinking = False` for `Direct`)

| Deterministic Suite (`T = 0.0`) | Stock `DeepSeek-V4.1-Flash-1214` | **`TinyERC1` (`checkpoints/tiny-erc1`)** | Token & Tool-Fidelity Outcome vs. Stock `1214` |
|---|---:|---:|---|
| **`Agentic19` Multi-File Repo Bugfixes** *(`<\|DSML\|>`, `effort = 75`)* | `16 / 19` (`84.2%`) · `8,165t` med / `8,848t` mean · `7.05` turns (`1` tool err) | **`16 / 19` (`84.2%`) · `5,489t` med / `7,085t` mean · `5.84` turns (`0` tool err)** | **`-32.8%` med / `-19.9%` mean tokens · `100.0%` (`139 / 139`) valid tool calls** |
| **`DSH + Nous Hermes 16` Multi-Turn CLI** *(`effort = 75`)* | `16 / 16` (`100.0%`) · `1,358t` mean · `6.06` turns (`0` tool err) | **`16 / 16` (`100.0%`) · `1,032t` mean · `5.62` turns (`0` tool err)** | **`100%` pass · `-24.0%` mean tokens · `0` tool errors** |
| **`GroundedFaith-Hard24` (`Think`)** *(Adversarial Context, `effort = 75`)* | `24 / 24` (`100.0%`, `0` halluc.) · `301.9t` mean | **`24 / 24` (`100.0%`, `0` halluc.) · `244.6t` mean** | **`0` hallucinations · `-19.0%` mean tokens** |
| **`GroundedFaith-Hard24` (`Direct`)** *(`enable_thinking = False`)* | `21 / 24` (`87.5%`) · `48.1t` mean | **`21 / 24` (`87.5%`) · `48.0t` mean** | **`0.0%` Direct-mode drift** (non-thinking behavior preserved) |

---

## 3. Serving on `christopherowen/spark-ds41f` & 5-Second Audit

### A. Serving `TinyERC1` (`deepseek-v4.1-flash-ultra`) on a `3`-Node DGX Spark `tp3-triangle` Cluster

Add the pinned `"lora"` block to your `spark-ds41f` profile (fetched and SHA-256 verified across all ranks automatically by `bin/spark doctor --download`), or point `"path"` at `checkpoints/tiny-erc1`:

```json
"lora": {
  "served_model_name": "deepseek-v4.1-flash-ultra",
  "repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC1",
  "revision": "90d5ec3fccc37538a81ef84ca7a8e293e1696e21",
  "sha256": "799ae05da3b626ad55a54be191968a31d9652f2a49daaa9d89803d37bde334f3"
}
```

### B. Audit Checkpoints, SHA-256 Digests, 6-Suite 13-Gram Seals & Paired `GPQA` Tables in 5 Seconds

```bash
git clone https://github.com/JordiPosthumus/ExamReflex.git
cd ExamReflex

# 1. Verify safetensors SHA-256 digests, hygiene scan, dataset audits & all 10 scripts' --self-test suites:
python3 scripts/verify_repo_hygiene.py

# 2. Verify TinyERC1 1214 dataset SHA-256s, 0 train/val overlap, 6-suite 13-gram seal & 80-tensor bundle:
python3 scripts/reproduce_from_scratch.py --verify-only

# 3. Recompute the 792-sample 4-epoch paired GPQA Diamond table & official Rein et al. domain/subdomain breakdown:
python3 scripts/score_gpqa_domains.py
```

---

## 4. Reproducing `TinyERC1` From Scratch

### Shipped `DeepSeek-V4.1-Flash-1214` Datasets & Manifests (`MIT` License)

| Dataset / Manifest File | Rows & Composition | Uncompressed `.jsonl` SHA-256 | 6-Suite `13`-Gram Gate |
|---|---|---|---:|
| `data/clean720_1214_train.jsonl.gz` (`clean720_1214_manifest.json`) | **`960` rows:** `720` Latin-square stratified 24-rollout SUP + `240` Stock `1214` RET (`120` Direct + `120` `effort=75` `<think>`) | `8c08a0dc2458780a...` | **`0` collisions** (`960 / 960` clean) |
| `data/val_ruler_45_1214.jsonl.gz` | **`45` rows:** Immutable held-out validation ruler (`0` task or sequence overlap with train) | `758a072a5d178363...` | **`0` collisions** (`45 / 45` clean) |
| `data/erc1_1214_optimal_trace_length_db.jsonl` | **`1,091` tasks:** Full 24-rollout `Q1..Q4` accuracy-by-length quartiles & `L_floor(Q)` regime database | `a6a333c7b0571797...` | Verified clean |

*(Verified with `0` 13-gram collisions against `Agentic19` [19], `DSH + Hermes 16` [16], `GPQA Diamond` [198], `HumanEval+` [164], `LiveCodeBench v6` [69], and `MBPP+` [500].)*

### Path A — Apple Silicon `512 GiB` Unified Memory (`mlx-stq-trainer` `MXFP4` `Boundary-20` — Exact Release Provenance)

The shipped `checkpoints/tiny-erc1` weights (`sha256: 799ae05d...`) were trained on a `512 GiB` Apple Silicon Mac using [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) (`MXFP4` quantized `DeepSeek-V4.1-Flash-1214` + precomputed `Boundary-20` cached stems) and exported losslessly to `spark-ds41f`'s 80-tensor native format via `scripts/export_spark_ds41f_lora.py`:

```bash
# Preview the exact audited mlx-stq-trainer command (240-step cosine, seed=20261217) & native export:
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc1 \
  --backend mlx \
  --trainer-dir ../mlx-stq-trainer \
  --pack /path/to/stq-model \
  --entries /path/to/b20_entries \
  --dry-run

# Run 1-command MLX training + cooled val_ruler_45 selection + spark-ds41f native export:
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc1 \
  --backend mlx \
  --trainer-dir ../mlx-stq-trainer \
  --pack /path/to/stq-model \
  --entries /path/to/b20_entries \
  --out-dir ./runs/tiny-erc1-spark
```

### Path B — Multi-GPU Linux CUDA (`PyTorch Boundary-30` Reference Trainer)

`scripts/train_exam_reflex_pytorch.py` provides a self-contained PyTorch / CUDA `Boundary-30` implementation of the exact `TinyERC1` objective (`3 SUP : 1 RET` deterministic tranche schedule, `240`-step Cosine, `lr = 7.5e-6`, `K2` interior `<think>` `192`-tok @ `0.50` + `128`-tok tail Teacher-KL @ `0.25`, direct 80-tensor `spark-ds41f` export). Because `DeepSeek-V4.1-Flash-1214` is a `552B` MoE (`~1.1 TB` in BF16; `~276 GB` for the `L30–39` suffix), running this full-precision PyTorch trainer end-to-end requires a multi-GPU CUDA node (`device_map="auto"`, e.g. `8×H100` / `8×B200`) rather than a single `128 GiB` DGX Spark node:

```bash
# Preview the resolved Boundary-30 training & export plan (zero GPU required):
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc1 \
  --backend pytorch-cuda \
  --dry-run

# Run multi-GPU Linux CUDA Boundary-30 prefix caching + L30-37 training + spark-ds41f export:
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc1 \
  --backend pytorch-cuda \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --b30-cache ./b30_cache \
  --out-dir ./runs/tiny-erc1-spark
```

---

## 5. Training Physics & Methodology (`1,091`-Task 24-Rollout Database)

Measuring **`1,091` twenty-four-rollout distributions** (`data/erc1_1214_optimal_trace_length_db.jsonl`, `>25,000` execution-verified Stock `1214` episodes at `effort = 75`, `T = 1.0`, `drop_thinking = False`) shaped three core design rules behind `TinyERC1`:

1. **Two Opposite Failure Regimes (`L_floor(Q)` vs. Over-Thinking Spirals):**
   Comparing natural-stop `PASS` vs. `FAIL` `<think>` lengths on the *same* prompt (`data/same_question_pass_vs_fail_receipts.json`) shows that blindly picking the shortest passing trace fails on hard problems with a non-zero error rate (`PASS > FAIL`, the **under-thinking floor** `L_floor(Q)`), whereas mastered or exception-dense tasks suffer **over-thinking spirals** (`PASS < FAIL`).
   - **Closed-loop multi-turn tool & CAD tasks** (`mt_multifile_repos`, `mt_tool_workflows`, `mt_solidcraft_cad`) select from the short verified plateau (`<= 4,500t` per turn, `0` tool errors), since tool execution supplies external verification.
   - **Open-loop single-turn competitive code & olympiad math** (`st_comp_code`, `st_comp_math`) select at **`p30`** (`30th` percentile of clean passes above `L_floor(Q)`) paired with **`K2` interior `<think>` + tail Teacher-KL** so internal counterexample falsification is preserved.
2. **What Early Streaming `WSD` Experiments Taught Us (`||BA||_F ≈ 0.26–0.28`):**
   During development, our early streaming `WSD` (`Warmup–Stable–Decay`) ablations (`T180`, `T360`, and an over-stepped `T540` at `||BA||_F = 0.345`) revealed that (a) pushing teacher-forced validation loss past `||BA||_F ≈ 0.28` begins clipping load-bearing algorithmic verification, (b) chronological streaming tranches skew task difficulty across training steps, and (c) auxiliary `--lam-stop` penalties spike warmup gradients and inflate Adam's `v_hat` (`β₂ = 0.999`) by `37.4×`. Retraining **`TinyERC1`** cleanly from zero in one Latin-square stratified `240`-step Cosine pass (`Clean-720`, `||BA||_F = 0.2802`) matched our best `T360` ablation to the decimal place on 475 matched `GPQA Diamond` rollouts (`92.63%` vs. `92.63%`, `10W / 10L`) while guaranteeing clean 1-command reproducibility.

---

## 6. Repository Layout

```text
ExamReflex/
├── checkpoints/
│   ├── tiny-erc1/                               # Official 1214 TinyERC1 native spark-ds41f L30-37 r=32 LoRA (sha256: 799ae05d...)
│   └── simple-candidate-1/                      # Appendix (1017): earlier SC1 split sushi/MLX 1-Pass LoRA
├── data/
│   ├── clean720_1214_train.jsonl.gz             # TinyERC1 1214 training set (720 stratified SUP + 240 Stock 1214 RET)
│   ├── val_ruler_45_1214.jsonl.gz               # Immutable 45-task held-out validation ruler for 1214
│   ├── erc1_1214_optimal_trace_length_db.jsonl  # 1,091-task 24-rollout 1214 Optimal Trace-Length Database
│   ├── gpqa_diamond_metadata.json               # Official Rein et al. 198-Q GPQA Diamond Domain & Subdomain metadata
│   ├── same_question_pass_vs_fail_receipts.json # Same-prompt PASS vs. FAIL length forensics across 2 regimes
│   ├── optimal_trace_length_db_v1_seed.jsonl    # Appendix (1017): 66-task 24-rollout Optimal Trace-Length DB seed
│   ├── sc1_goldilocks300_train.jsonl.gz         # Appendix (1017): SC1 training set (300 Goldilocks + 96 RET)
│   ├── sc2_pure_stock_train.jsonl.gz            # Appendix (1017): SC2 Pure-Stock @ T=1.0 set (304 Goldilocks + 96 RET)
│   ├── sc2_multiturn_conversations.jsonl.gz     # Appendix (1017): 59 human-readable OpenAI messages+tools traces
│   └── manifests/
│       ├── clean720_1214_manifest.json          # TinyERC1 1214 SHA-256 digests, stratification & 6-suite 13-gram seal
│       ├── sc1_goldilocks300_manifest.json      # Appendix (1017): SC1 provenance & filter counts
│       └── sc2_pure_stock_manifest.json         # Appendix (1017): SC2 provenance & filter counts
├── receipts/
│   ├── tiny_erc1_1214/                          # TinyERC1 1214 training receipt, 792-row GPQA outcomes, 4-seed LCB & simple evals
│   ├── stock_1214/                              # Unmodified Stock 1214 792-row GPQA outcomes & simple evals summary
│   ├── sc1_1pass/                               # Appendix (1017): SC1 scorecard, loss curve & 198-Q GPQA outcomes
│   └── stock_t1/                                # Appendix (1017): Unmodified Stock 1017 198-Q GPQA outcomes
└── scripts/
    ├── reproduce_from_scratch.py                # 1-command TinyERC1 audit & from-scratch reproduction driver (MLX & CUDA)
    ├── train_exam_reflex_lora.py                # Apple Silicon MLX Boundary-20 single-pass trainer + native exporter
    ├── train_exam_reflex_pytorch.py             # Multi-GPU Linux CUDA PyTorch Boundary-30 reference trainer
    ├── export_spark_ds41f_lora.py               # Split core/coda or PyTorch LoRA -> spark-ds41f 80-tensor converter
    ├── score_gpqa_domains.py                    # Official Rein et al. GPQA Domain/Subdomain paired McNemar & bootstrap scorer
    ├── optimal_trace_length_db.py               # 24-rollout Q1..Q4 quartile, L_floor(Q) & regime selector
    ├── exam_reflex_generator.py                 # Uncapped-turn staged 24-try Pure-Stock generator & DB builder
    ├── decontam_13gram.py                       # Exact 13-gram benchmark decontamination filter & verifier
    ├── eval_gpqa_diamond.py                     # Live OpenAI-endpoint GPQA Diamond evaluator (effort=high, temp=1.0)
    ├── filter_goldilocks.py                     # Appendix (1017): two-sided Goldilocks band & empty-think guard
    └── verify_repo_hygiene.py                   # Automated SHA-256, dataset audit, hygiene & 10-script self-test suite
```

---

## Appendix A — Earlier `DeepSeek-V4.1-Flash-1017` Causal Falsification Study (`SC1` / `SC2`)

Before `DeepSeek-V4.1-Flash-1214` was released, we ran an initial causal falsification study on `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`checkpoints/simple-candidate-1`, `data/sc1_goldilocks300_train.jsonl.gz`, `data/sc2_pure_stock_train.jsonl.gz`) testing whether a pure single-pass `L30–37` rank-`32` LoRA (`0` recurrent loops, `0` Stage-2 DPO) trained on `~300` two-sided "Goldilocks" trajectories (`220..3,600t` single-turn, `110..4,500t` multi-turn via `scripts/filter_goldilocks.py`) could match or beat heavier `31M–63M` looped adapters:
- On `1017`, `Simple Candidate 1` (`SC1`) preserved `GPQA Diamond` (`181 / 198 = 91.4%` vs. Stock `181 / 198`, `-26.3%` median tokens; `25 / 25` Quantum Mechanics in `601t` median), tied full `LiveCodeBench v6 lcb53` (`47 / 53 = 88.7%`, `-14.9%` median tokens), and lifted `Agentic19` (`16 / 19 → 18 / 19`, `-18.9%` median tokens) and `GroundedFaith-Hard24` (`23 / 24 → 24 / 24`).
- Those `1017` findings motivated scaling up to the `1,091`-task 24-rollout `L_floor(Q)` database and retraining **`TinyERC1`** natively on `DeepSeek-V4.1-Flash-1214`. To score the archived `1017` `GPQA Diamond` receipts by official Rein et al. domains and subdomains, run:
  ```bash
  python3 scripts/score_gpqa_domains.py --paired \
    receipts/stock_t1/gpqa_diamond_outcomes.jsonl \
    receipts/sc1_1pass/gpqa_diamond_outcomes.jsonl
  ```

---

## Credits & License

- **License:** MIT (`LICENSE`).
- **Upstream Acknowledgements:** Built on **[Christopher Owen](https://github.com/christopherowen)**'s [`spark-ds41f`](https://github.com/christopherowen/spark-ds41f), **[Jason Titus](https://github.com/jasontitus)**'s [`mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) ([PR #11](https://github.com/jasontitus/mlx-stq-trainer/pull/11)) & [`dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval), and **[`beamivalice/sushi`](https://github.com/beamivalice/sushi)**.
