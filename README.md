# ExamReflex — `TinyERC1`, `TinyERC2`, `TinyERC3`, `TinyERC4` & `TinyERC5` for `DeepSeek-V4.1-Flash-1214`

![TinyERC5 — Seeing What's Actually There: Multimodal Vision & Pass-vs-Pass Brevity DPO for DeepSeek-V4.1-Flash-1214](assets/tinyerc5_hero.jpg)

Open-source weights (`MIT`), **`1,091`-task 24-rollout Optimal Trace-Length Database**, balanced **Stage-2 through Stage-5 Focal Goldilocks / Dual-Overthinker / Multimodal Vision & Brevity DPO preference pairs**, evaluation receipts, and **1-command from-scratch reproduction kit** for **`TinyERC1`** (Stage-1 SFT + Teacher-KL), **`TinyERC2`** (+80-Step Balanced `<think>`-Only Goldilocks DPO), **`TinyERC3`** (+53-Step On-Policy Focal Same-Prompt Triplet `<think>`-Only DPO), **`TinyERC4`** (*"The Watts Method"* — +46-Step On-Policy Dual-Overthinker Focal `<think>`-Only DPO + `K3` Turn-Spanning DSML KL), and **`TinyERC5`** (*"Seeing What's Actually There"* — +144-Step Multimodal `mm1_` Vision, Pass-vs-Pass Brevity & 4-Way `K3` DPO, reaching **`92.68%` (`734/792`) on paired `GPQA Diamond`**, **`46/50` (`92%`) on `Holdout-50`**, and **`17/19` (`19/19` public) on `Agentic19`**): surgical **`17.10M`-parameter (`0.0031%` of `552B`; `65 MiB`) single-pass late-layer (`L30–37`) LoRAs** for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f4`).

- **Blog Write-Ups:**
  - **`TinyERC5` (*"Seeing What's Actually There: TinyERC5"* — +144-Step Multimodal Vision, Pass-vs-Pass Brevity & Everyday Agency DPO):** [`jordisblog.com/posts/tinyerc5-1214/`](https://jordisblog.com/posts/tinyerc5-1214/)
  - **`TinyERC4` (*"Watt's Up with TinyERC4?"* — +46-Step Dual-Overthinker Focal DPO):** [`jordisblog.com/posts/tinyerc4-1214/`](https://jordisblog.com/posts/tinyerc4-1214/)
  - **`TinyERC3` (+53-Step Focal Triplet DPO):** [`jordisblog.com/posts/tinyerc3-1214/`](https://jordisblog.com/posts/tinyerc3-1214/)
  - **`TinyERC2` (+80-Step Goldilocks DPO):** [`jordisblog.com/posts/tinyerc2-1214/`](https://jordisblog.com/posts/tinyerc2-1214/)
  - **`TinyERC1`:** [`jordisblog.com/posts/tinyerc1-1214/`](https://jordisblog.com/posts/tinyerc1-1214/)
  - **`Hourglass` 60-Minute Benchmark:** [`jordisblog.com/posts/hourglass-benchmark/`](https://jordisblog.com/posts/hourglass-benchmark/)
  - **Procedural 3D WebGL Scenes (`TinyERC3` *Last Ride* & *Skeleton Warrior*):** [`jordisblog.com/scenes/`](https://jordisblog.com/scenes/)
- **Hugging Face Weights (`MIT`, native `christopherowen/spark-ds41f` 80-tensor bundles):**
  - **`TinyERC5` (Stage-5 Multimodal Vision, Brevity & Everyday Agency DPO — *"Seeing What's Actually There"*):** [`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC5`](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC5)
    - Pinned 40-hex weights `revision`: `69b12d5e8d0d10c2065d4529655c8f8aac8ed1d2`
    - Pinned `adapter_model.safetensors` `sha256` (`checkpoints/tiny-erc5`): `6198d55a1782f1a1bf0148a510ebad1b50bba1d880c4ecec9365a838f6b3adce`
  - **`TinyERC4` (Stage-4 Dual-Overthinker Focal DPO — *"The Watts Method"*):** [`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC4`](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC4)
    - Pinned 40-hex weights `revision`: `318c317632c6636ec1fb5ba4eeb6f6392652599e`
    - Pinned `adapter_model.safetensors` `sha256` (`checkpoints/tiny-erc4`): `f4ac6a4f8d7aad42007abebb8926ab919cce7e790bf38e49950be4d85d68e949`
  - **`TinyERC3` (Stage-3 On-Policy Focal Same-Prompt Triplet DPO):** [`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3`](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3)
    - Pinned 40-hex weights `revision`: `43acfdccb245164c7ec072eb13be9502a997c3e8`
    - Pinned `adapter_model.safetensors` `sha256` (`checkpoints/tiny-erc3`): `87eeb0dc443bb76df3f8e879918deef274c6ca3da5ab7e2c7dce68557fc14aeb`
  - **`TinyERC2` (Stage-2 Goldilocks DPO):** [`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2`](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2)
    - Pinned 40-hex weights `revision`: `51d564197d509291d07c404eba56d9143664ee7b`
    - Pinned `adapter_model.safetensors` `sha256` (`checkpoints/tiny-erc2`): `7ba2fd567fc7762c1901c3928c497668542931a5713c1f4b2b6ed0a77693b1a1`
  - **`TinyERC1` (Stage-1 Single-Pass Clean-720 SFT + KL):** [`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC1`](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC1)
    - Pinned 40-hex weights `revision`: `90d5ec3fccc37538a81ef84ca7a8e293e1696e21`
    - Pinned `adapter_model.safetensors` `sha256` (`checkpoints/tiny-erc1`): `799ae05da3b626ad55a54be191968a31d9652f2a49daaa9d89803d37bde334f3`
- **Serving Runtime & 3-Boot `A-B-A` Qualification:** Loads natively into **Christopher Owen**'s **[`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)** (`candidate-85+` / `candidate-86`, [PR #1441](https://github.com/christopherowen/spark-ds41f/pull/1441)) at **`~99%` of native token speed (`~0.9%–1.2%` per-token cost)** with **`0-ULP` bit-identical Stock isolation**, `0%` `DSpark` speculative draft-acceptance loss, and `<= 0.10 GiB` extra memory per rank.
- **60-Minute Real-Work Benchmark Harness:** **[`JordiPosthumus/hourglass`](https://github.com/JordiPosthumus/hourglass)** (`v4.1.0`, frozen `Pi 0.85.1` coding agent, `net-hour-v3` protocol).

---

## 1. Plain-English Overview: Teaching `1214` When to Put the Chalk Down

Modern reasoning models frequently keep pacing at the chalkboard long after they have already solved the problem — burning thousands of tokens in RL-trained *"never-put-the-chalk-down"* verification loops and occasionally talking themselves *out* of a right answer.

Instead of retraining a `552B` MoE, **`TinyERC1`** adjusts just **`0.003%` of the weights** (`L30–37` only; `L0–29` and `L38–39` `100%` frozen, trained cleanly from scratch in ~90 minutes on a single `512 GiB` Apple Silicon Mac via **Jason Titus**'s [`mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer)) to calibrate when to think deeply and when to stop:

1. **Sharper Out-of-Distribution Reasoning (`89.65% → 92.05%` on `GPQA Diamond`):** Across `792` paired PhD science rollouts (`4` epochs × `198` Qs, exact McNemar `p = 0.0043`), accuracy jumps **`+2.40 pp`** — including **`100 / 100` on Quantum Mechanics**, **`+4.17 pp` on Organic Chemistry**, and **`+8.33 pp` on Molecular Biology** — despite **zero science questions in training**.
2. **`+24.35%` More Real Work Per Hour (`171.00 → 212.64` on `Hourglass`):** In a contention-free 60-minute active coding, repository-discovery, and multimodal chart-vision sprint ([`JordiPosthumus/hourglass`](https://github.com/JordiPosthumus/hourglass)), `1214 + TinyERC1` solves **`130 / 131` challenges (`99.24%` accuracy, `95.7%` of the entire bank ceiling)** vs. `106 / 108` (`98.15%`) for Stock `1214` — completing **`+24` more tasks in the same hour** with **half as many wrong submissions**.
3. **Essentially Free Per-Token Serving (`~99%` Native Speed in 3-Boot `A-B-A` Qualification):** Thanks to Christopher Owen's CUDA-graphed per-request row-masked TileLang LoRA engine in `spark-ds41f` ([PR #1441](https://github.com/christopherowen/spark-ds41f/pull/1441)), `TinyERC1` adds `0` proven slowdown at `c16` (`-0.91% / -0.88%`, `same`), `~1.2%` per-token cost at `c8` (`-1.22% / -1.26%`), `same` window mean at `c1`, and `0` `DSpark` draft-acceptance degradation alongside `4 / 4` greedy SHA-256 bit-exact concurrent Stock serving — with clear kernel-fusion headroom (`wq_a + wkv` shared-input LoRA fusion / TileLang epilogue folding) toward `~0%`.

---

## 2. Evaluation Scorecard: `TinyERC1` vs. Unmodified Stock `DeepSeek-V4.1-Flash-1214`

### A. Contention-Free 60-Minute `Hourglass` Sprint (`net-hour-v3`, `JordiPosthumus/hourglass` `v4.1.0`)

Both `1214` Stock and `1214 + TinyERC1` ran contention-free back-to-back through frozen `Pi 0.85.1` on an isolated, gateway-drained `3× DGX Spark` `tp3-triangle` ring (`christopherowen/spark-ds41f` `candidate-86-r1`, `1,048,576` context, native High `effort = 75`, `T = 1.0`, `top_p = 1.0` fused TP-sharded `sink_rejection`) over a private, contamination-free `135`-question / `222.14`-point bank (`-1` penalty per wrong submission within `3,600` active seconds):

| Model & Local Cluster (`3,600` Active Seconds) | Net / `222.14` Pts | Solved / Attempted | Gross / Penalties / Timeouts | Category Breakdown (Text · Vision · Repo Discovery) |
|---|---:|---:|---|---:|
| **`DeepSeek-V4.1-Flash-1214 + TinyERC1`** *(`3× DGX Spark` `tp3-triangle`, High `75`)* | **`212.64` (`+24.35%` · `95.7%` ceiling)** | **`130 / 131` (`99.24%`)** | **`213.64` gross · `-1` pen · `0` timeouts** | **Text `150.75` (`92/93`) · Vision `61.89` (`38/38 = 100%`) · Discovery `14/14` (`100%`)** |
| `DeepSeek-V4.1-Flash-1214` Stock *(`3× DGX Spark` `tp3-triangle`, High `75`)* | `171.00` (`77.0%` ceiling) | `106 / 108` (`98.15%`) | `173.00` gross · `-2` pen · `0` timeouts | Text `119.00` (`74/76`) · Vision `52.00` (`32/32 = 100%`) · Discovery `11/12` |
| `DeepSeek-V4.1-Flash-1017` Stock *(`3× DGX Spark` `tp3-triangle`, High `75` — historical)* | `100.70` | `65` solved | Historical 1-hr baseline | Text `76.25` · Vision `24.44` |
| `Qwen3.8-Flash-Next hibrid48` *(`2× DGX Spark` RDMA TP2, XHigh — historical)* | `96.20` | `61` solved | Historical 1-hr baseline | Same `135`-question / `222.14`-pt bank |
| `Qwen3.8-Flash-Next 8-bit` *(`512 GiB` Apple Silicon, Medium — historical)* | `85.80` | `55` solved | Historical 1-hr baseline | Same `135`-question / `222.14`-pt bank |
| `GLM-5.3-Flash EXL3 TensorFold` *(`2× DGX Spark` TP2, Max — historical)* | `30.70` | `21` solved | Historical 1-hr baseline | Same `135`-question / `222.14`-pt bank |

### B. Multi-Epoch & Multi-Seed Sampled Benchmarks (`effort = 75`, `temperature = 1.0`, `top_p = 1.0`, `64k` Max Tokens)

![TinyERC2 — Adding Balanced 50/50 Goldilocks DPO onto TinyERC1](assets/tinyerc2_hero.jpg)

| Benchmark (`effort = 75`, `T = 1.0`) | Stock `DeepSeek-V4.1-Flash-1214` | `1214 + TinyERC2` | `1214 + TinyERC3` | `1214 + TinyERC4` | **`1214 + TinyERC5` (`checkpoints/tiny-erc5`)** |
|---|---:|---:|---:|---:|---:|
| **`GPQA Diamond` (`4 Epochs × 198 Q = 792` Paired)** | `89.65% ± 1.83%` (`710 / 792`) · `3,852t` mean / `1,596.5t` med | `92.42% ± 1.66%` (`732 / 792`, `p = 0.00094`) | `91.41% ± 1.78%` (`724 / 792`, `p = 0.0488`) | `91.79% ± 1.72%` (`727 / 792`, `p = 0.0095`) · `1,576.5t` med | **`92.68% ± 1.62%` (`734 / 792` — Series High, `+3.03 pp` vs Stock, `p = 0.0015`, `176/198` `4/4`) · `3,753t` mean** |
| **`Holdout-50` Reality Gate (`100` Paired Episodes)** | `45 / 50` (`90%`) · `77.0%` clean · `2,580t` pass mean | — | `45 / 50` (`90%`) · `77.0%` clean · `2,148t` pass mean | `44 / 50` (`88%`) · `76.0%` clean · `2,445t` pass mean | **`46 / 50` (`92%` — Series High) · `78.0%` clean · `87.5%` git hygiene · `1,854t` pass mean (`-24.2%` vs ERC4)** |
| **`LiveCodeBench v6` `hard20_disjoint` (`4 Seeds = 80` Runs)** | `72 / 80` (`90.0%`, `18/20 >=3/4`) · `5,505.5t` med | `68 / 80` (`85.0%`, `17/20 >=3/4`) · `4,456.5t` med | `70 / 80` (`87.5%`, `18/20 >=3/4`) · `5,367t` med | `69 / 80` (`86.25%`, `17/20 >=3/4`) · `5,629t` med | **`68 / 80` (`85.0%`, `18/20 >=3/4`, `0` caps) · `4,376.5t` med (`-22.2%` vs ERC4, Series Low)** |

*(Note on `LiveCodeBench Hard-20` & `TinyERC3`: Stage-3 On-Policy Focal Same-Prompt Triplet DPO recovered both `abc399_e` from `1/4 -> 3/4` and `arc196_a` from `3/4 -> 4/4`, restoring question-level `>=3/4` reliability back to Stock `1214`'s full **`18 / 20` (`90.0%`)** while cutting mean tokens across all `80` rollouts by **`-10.8%`** (`8,818t -> 7,863t`).)*

### C. Official Rein et al. `GPQA Diamond` Domain & Subdomain Breakdown (`792` Paired Samples @ `effort = 75`, `T = 1.0`)

Grouped strictly by Rein et al.'s unmodified `gpqa_diamond.csv` **`High-level domain`** and **`Subdomain`** columns (`0` science, chemistry, or biology questions in `TinyERC1` training; recomputable via `python3 scripts/score_gpqa_domains.py`):

| Official `GPQA Diamond` Domain / Subdomain | Rollouts (`4 × Q`) | Stock `1214` | **`1214 + TinyERC1`** | Delta vs. Stock `1214` | Median Tokens (`TinyERC1` vs. Stock) |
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

### D. Deterministic Agentic & Groundedness Benchmarks (`temperature = 0.0`, `effort = 75` for `Think`, `enable_thinking = False` for `Direct`)

| Deterministic Suite (`T = 0.0`) | Stock `DeepSeek-V4.1-Flash-1214` | `1214 + TinyERC2` | `1214 + TinyERC3` | `1214 + TinyERC4` | **`1214 + TinyERC5` (`checkpoints/tiny-erc5`)** |
|---|---:|---:|---:|---:|---:|
| **`Agentic19` Multi-File Repo Bugfixes** *(Native DSML, `effort = 75`)* | `16 / 19` (`18` pub) · `8,165t` med (`1` err) | `17 / 19` · `4,970t` med (`0` err) | `19 / 19` (`100%`) · `7,147t` med (`0` err) | `16 / 19` (`18` pub) · `5,865t` med (`0` err) | **`17 / 19` (`19 / 19` pub = `100%`) · `5,369t` med (`-34.2%` vs Stock, `0` tool err)** |
| **`DSH + Nous Hermes 16` Multi-Turn CLI** *(`effort = 75`)* | `16 / 16` (`100.0%`) · `1,358t` mean (`0` err) | `16 / 16` · `993t` mean (`0` err) | `16 / 16` · `1,058t` mean | `16 / 16` · `937t` mean (`0` err) | **`16 / 16` (`100.0%`, `93.8%` parallel-batched) · `1,063t` mean (`-21.8%` vs Stock, `0` err)** |
| **`GroundedFaith-Hard24` (`Think`)** *(Adversarial Context, `effort = 75`)* | `24 / 24` (`100.0%`, `0` halluc.) · `301.9t` mean | `24 / 24` · `289.0t` mean | `24 / 24` · `237.4t` mean | `24 / 24` · `266.5t` mean | **`24 / 24` (`100.0%`, `0` halluc.) · `318.6t` mean** |
| **`GroundedFaith-Hard24` (`Direct`)** *(`enable_thinking = False`)* | `21 / 24` (`87.5%`) · `48.1t` mean | `21 / 24` · `47.9t` mean | `21 / 24` · `47.9t` mean | `21 / 24` · `48.8t` mean | **`21 / 24` (`87.5%`) · `48.1t` mean (`0.0%` Direct-mode drift)** |

### E. 3-Boot `A-B-A` `sampled` Hardware Qualification on `christopherowen/spark-ds41f` `candidate-86` ([PR #1441](https://github.com/christopherowen/spark-ds41f/pull/1441))

Interleaved 3-boot `A1 → B → A2` Sonar qualification on an isolated, gateway-drained `3× DGX Spark` `tp3-triangle` ring (`0` failed or foreign requests across all `9` Sonar steps; production `sampled` suite at `T = 1.0`, `top_p = 1.0`, fixed per-request seeds, reported strictly as signed relative percentages):

| Qualification Check (`tp3-triangle` · `sampled` @ `T=1.0, top_p=1.0`) | `A1 vs. B` Signed Delta | `A2 vs. B` Signed Delta | `A1 → A2` Drift | Verdict |
|---|---:|---:|---:|---|
| **`c16` Closed-Loop Throughput** *(16 streams)* | `-0.91% ± 1.12%` | `-0.88% ± 1.09%` | `+0.04%` | **`same` (`no-proven-change`)** |
| **`c8` Closed-Loop Throughput** *(8 streams)* | `-1.22% ± 0.97%` | `-1.26% ± 1.08%` | `-0.03%` | **`~1.2%` per-token LoRA overhead** |
| **`c1` Single-Stream Closed-Loop** *(window mean / paired decode)* | `-2.75% ± 5.68%` (`-2.09%` paired) | `-3.25% ± 5.52%` (`-2.74%` paired) | `+0.05%` | **`same` window mean** |
| **`DSpark` Speculative Draft Acceptance** *(`accepted / draft`)* | Matched across `c16`, `c8`, `c1` | Matched across `c16`, `c8`, `c1` | Within noise | **`same` (`0` proven draft-acceptance degradation)** |
| **Concurrent `0-ULP` Stock Isolation & Safety Gates** | `4/4` greedy SHA-256 `A1 == B == A2` | `dual_probe.py` `9/9` PASS | `tool_gate.py` `6/6` PASS | **`100%` bit-exact Stock isolation (`0` derailments)** |

---

## 3. Serving on `christopherowen/spark-ds41f` & 5-Second Audit

### A. Serving `TinyERC5` (`TinyERC4` / `TinyERC3` / `TinyERC2` / `TinyERC1`) on a DGX Spark Cluster

Add the pinned `"ultra"` / `"lora"` block to your `spark-ds41f` profile (fetched and SHA-256 verified across all ranks automatically by `bin/spark doctor --download`), or point `"path"` at `checkpoints/tiny-erc5`:

```json
"ultra": {
  "served_model_name": "deepseek-v4.1-flash-ultra",
  "repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC5",
  "revision": "69b12d5e8d0d10c2065d4529655c8f8aac8ed1d2",
  "sha256": "6198d55a1782f1a1bf0148a510ebad1b50bba1d880c4ecec9365a838f6b3adce"
}
```

*(For Stage-4 `TinyERC4`, use `"repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC4"`, `"revision": "318c317632c6636ec1fb5ba4eeb6f6392652599e"`, `"sha256": "f4ac6a4f8d7aad42007abebb8926ab919cce7e790bf38e49950be4d85d68e949"`. For Stage-3 `TinyERC3`, use `"repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3"`, `"revision": "43acfdccb245164c7ec072eb13be9502a997c3e8"`, `"sha256": "87eeb0dc443bb76df3f8e879918deef274c6ca3da5ab7e2c7dce68557fc14aeb"`. For Stage-2 `TinyERC2`, use `"repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2"`, `"revision": "51d564197d509291d07c404eba56d9143664ee7b"`, `"sha256": "7ba2fd567fc7762c1901c3928c497668542931a5713c1f4b2b6ed0a77693b1a1"`. For Stage-1 `TinyERC1`, use `"repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC1"`, `"revision": "90d5ec3fccc37538a81ef84ca7a8e293e1696e21"`, `"sha256": "799ae05da3b626ad55a54be191968a31d9652f2a49daaa9d89803d37bde334f3"`.)*

### B. Audit Checkpoints, SHA-256 Digests, 6-Suite 13-Gram Seals & Paired `GPQA` Tables in 5 Seconds

```bash
git clone https://github.com/JordiPosthumus/ExamReflex.git
cd ExamReflex

# 1. Verify safetensors SHA-256 digests, hygiene scan, dataset audits & all 14 scripts' --self-test suites:
python3 scripts/verify_repo_hygiene.py

# 2. Verify TinyERC1..5 1214 dataset SHA-256s, 0 overlap, 6-suite 13-gram seals & 80-tensor bundles:
python3 scripts/reproduce_from_scratch.py --preset tiny-erc1 --verify-only
python3 scripts/reproduce_from_scratch.py --preset tiny-erc2 --verify-only
python3 scripts/reproduce_from_scratch.py --preset tiny-erc3 --verify-only
python3 scripts/reproduce_from_scratch.py --preset tiny-erc4 --verify-only
python3 scripts/reproduce_from_scratch.py --preset tiny-erc5 --verify-only

# 3. Recompute the 792-sample 4-epoch paired GPQA Diamond tables (Stock 1214 vs TinyERC5 = 92.68%, p = 0.0015):
python3 scripts/score_gpqa_domains.py
python3 scripts/score_gpqa_domains.py --paired \
  receipts/stock_1214/gpqa_diamond_4epoch_outcomes.jsonl \
  receipts/tiny_erc5_1214/gpqa_diamond_4epoch_outcomes.jsonl
```

---

## 4. Reproducing `TinyERC1` Through `TinyERC5` From Scratch

### Shipped `DeepSeek-V4.1-Flash-1214` Datasets & Manifests (`MIT` License)

| Dataset / Manifest File | Rows & Composition | Uncompressed `.jsonl` SHA-256 | 6-Suite `13`-Gram Gate |
|---|---|---|---:|
| `data/clean720_1214_train.jsonl.gz` (`clean720_1214_manifest.json`) | **`960` rows:** `720` Latin-square stratified 24-rollout SUP + `240` Stock `1214` RET (`120` Direct + `120` `effort=75` `<think>`) | `8c08a0dc2458780a...` | **`0` collisions** (`960 / 960` clean) |
| `data/tinyerc2_1214_dpo_train.jsonl.gz` (`tinyerc2_1214_dpo_manifest.json`) | **`80` balanced steps (`400` rows):** `80` Anti-Rush `PASS > FAIL` pairs + `80` Anti-Spiral `PASS > FAIL` pairs + `80` Stock `1214` RET (`40` Direct + `40` `effort=75` `<think>`) | `78fe3796bb034543...` | **`0` collisions** (`352 / 352` unique clean) |
| `data/tinyerc2_1214_dpo_holdout.jsonl.gz` | **`11` unseen pairs:** Disjoint out-of-sample preference holdout (`4` Anti-Rush + `7` Anti-Spiral; `0` train overlap) | `1d0d4ca660a388c2...` | **`0` collisions** (included in `352 / 352`) |
| `data/tinyerc3_1214_dpo_train.jsonl.gz` (`tinyerc3_1214_dpo_manifest.json`) | **`53` balanced steps (`106` pairs + `53` RET):** On-policy `TinyERC2` focal triplets (`16` coupled same-prompt triplet steps, `0` prose/lit) | Verified in manifest | **`0` collisions** (`273 / 273` unique clean) |
| `data/tinyerc3_1214_dpo_holdout.jsonl.gz` | **`16` unseen pairs:** `8` Anti-Rush + `8` Anti-Spiral disjoint same-prompt holdout pairs (`0` train overlap) | Verified in manifest | **`0` collisions** (included in `273 / 273`) |
| `data/tinyerc4_1214_dpo_train.jsonl.gz` (`tinyerc4_1214_dpo_manifest.json`) | **`46` Dual-Overthinker steps (`138` pairs + `46` 3-way Stock RET):** On-policy `TinyERC3` Test-Not-Guess, Multi-Angle Visual & Workspace Hygiene pairs + `K3` Turn-Spanning DSML KL | Verified in manifest | **`0` collisions** (`333 / 333` unique clean) |
| `data/tinyerc4_1214_dpo_holdout.jsonl.gz` | **`20` unseen pairs:** `8` Anti-Rush + `12` Anti-Spiral disjoint same-prompt holdout pairs (`0` train overlap) + `data/val_dsml_tool_8_1214.jsonl.gz` (`8` pure DSML rows) | Verified in manifest | **`0` collisions** (included in `333 / 333`) |
| `data/tinyerc5_1214_dpo_train.jsonl.gz` (`tinyerc5_1214_dpo_manifest.json`) | **`144` Multimodal + Brevity steps (`426` pairs + `144` 4-way Stock RET):** On-policy `TinyERC4` Multimodal `mm1_` Vision (`226` image seqs), Pass-vs-Pass Brevity (`59` pairs), `Hermes` & Research, and Git Hygiene + `K3` DSML KL | Verified in manifest | **`0` collisions** (`955 / 955` unique clean) |
| `data/tinyerc5_1214_dpo_holdout.jsonl.gz` | **`28` unseen pairs:** `14` Anti-Rush + `14` Anti-Spiral disjoint Wave A–D holdout pairs (`0` train overlap; `64.3%` win rate at selected Step 120) | Verified in manifest | **`0` collisions** (included in `955 / 955`) |
| `data/tinyerc5_1214_mm1_images.tar.gz` | **`790` clean-room `MIT` PNGs (`1.45 MiB`):** Deduplicated `<sha256>.png` synthetic CAD, GUI crop, WebGL & visual-diff frames covering `100%` (`1,651` spans / `226` `mm1_` seqs) of Stage-5 multimodal inputs | `45ef43b0176a8205...` (`tar`) | **`790 / 790` SHA-256 verified** |
| `data/val_ruler_45_1214.jsonl.gz` | **`45` rows:** Immutable held-out validation ruler (`0` task or sequence overlap with train) | `758a072a5d178363...` | **`0` collisions** (`45 / 45` clean) |
| `data/erc1_1214_optimal_trace_length_db.jsonl` | **`1,091` tasks:** Full 24-rollout `Q1..Q4` accuracy-by-length quartiles & `L_floor(Q)` regime database | `a6a333c7b0571797...` | Verified clean |

*(Verified with `0` 13-gram collisions against `Agentic19` [19], `DSH + Hermes 16` [16], `GPQA Diamond` [198], `HumanEval+` [164], `LiveCodeBench v6` [69], and `MBPP+` [500].)*

### Path A — Apple Silicon `512 GiB` Unified Memory (`mlx-stq-trainer` `MXFP4` `Boundary-20` — Exact Release Provenance)

The shipped `checkpoints/tiny-erc1` weights (`sha256: 799ae05d...`) were trained cleanly from scratch in ~90 minutes on a `512 GiB` Apple Silicon Mac using [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) (`MXFP4` quantized `DeepSeek-V4.1-Flash-1214` + precomputed `Boundary-20` cached stems) and exported losslessly to `spark-ds41f`'s 80-tensor native format via `scripts/export_spark_ds41f_lora.py`:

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
# Run 1-command Stage-2 Goldilocks DPO (`TinyERC1 -> TinyERC2`, 80 balanced <think>-only steps) on MLX:
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc2 \
  --backend mlx \
  --trainer-dir ../mlx-stq-trainer \
  --pack /path/to/stq-model \
  --entries /path/to/b20_entries \
  --out-dir ./runs/tiny-erc2-spark

# Run 1-command Stage-3 Focal Same-Prompt Triplet DPO (`TinyERC2 -> TinyERC3`, 53 steps) on MLX:
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc3 \
  --backend mlx \
  --trainer-dir ../mlx-stq-trainer \
  --pack /path/to/stq-model \
  --entries /path/to/b20_entries \
  --out-dir ./runs/tiny-erc3-spark

# Run 1-command Stage-4 Dual-Overthinker Focal DPO (`TinyERC3 -> TinyERC4`, 46 steps, "The Watts Method") on MLX:
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc4 \
  --backend mlx \
  --trainer-dir ../mlx-stq-trainer \
  --pack /path/to/stq-model \
  --entries /path/to/b20_entries \
  --out-dir ./runs/tiny-erc4-spark

# Run 1-command Stage-5 Multimodal Vision & Brevity Focal DPO (`TinyERC4 -> TinyERC5`, 144 steps, selected Step 120) on MLX:
# (Optional: rehydrate the 226 mm1_ rows with base64 PNGs from data/tinyerc5_1214_mm1_images.tar.gz for mxfp4_b20_produce.py --rows-jsonl)
python3 scripts/train_tinyerc5_dpo.py --rehydrate-mm1-jsonl ./runs/tinyerc5_mm1_rows.jsonl
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc5 \
  --backend mlx \
  --trainer-dir ../mlx-stq-trainer \
  --pack /path/to/stq-model \
  --entries /path/to/b20_entries \
  --out-dir ./runs/tiny-erc5-spark
```

### Path B — Multi-GPU Linux CUDA (`PyTorch Boundary-30` Reference Trainer)

`scripts/train_exam_reflex_pytorch.py` and `scripts/train_tinyerc{2,3,4,5}_dpo.py --backend pytorch-cuda` provide self-contained PyTorch / CUDA `Boundary-30` implementations across all five stages (`TinyERC1` 240-step SFT + `K2` KL, `TinyERC2` 80-step balanced Goldilocks DPO, `TinyERC3` 53-step focal triplet DPO, `TinyERC4` 46-step Dual-Overthinker + `K3` DSML Teacher-KL DPO, and `TinyERC5` 144-step / cooled Step-120 Multimodal `mm1_` `ViT + Aligner` + `K3` DPO using `data/tinyerc5_1214_mm1_images.tar.gz`, with lossless chunked FP32 `log_softmax` and direct 80-tensor `spark-ds41f` export). Because `DeepSeek-V4.1-Flash-1214` is a `552B` MoE (`~1.1 TB` in BF16; `~276 GB` for the `L30–39` suffix), running this full-precision PyTorch trainer end-to-end requires a multi-GPU CUDA node (`device_map="auto"`, e.g. `8×H100` / `8×B200`) rather than a single `128 GiB` DGX Spark node:

```bash
# Preview the resolved Boundary-30 training & export plan (zero GPU required):
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc1 \
  --backend pytorch-cuda \
  --dry-run

# Run multi-GPU Linux CUDA Boundary-30 prefix caching + L30-37 TinyERC1 training + spark-ds41f export:
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc1 \
  --backend pytorch-cuda \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --b30-cache ./b30_cache \
  --out-dir ./runs/tiny-erc1-spark

# Run multi-GPU Linux CUDA Stage-2 Goldilocks DPO (`TinyERC1 -> TinyERC2`, 80 steps):
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc2 \
  --backend pytorch-cuda \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --b30-cache ./b30_cache \
  --out-dir ./runs/tiny-erc2-spark

# Run multi-GPU Linux CUDA Stage-3 Focal Same-Prompt Triplet DPO (`TinyERC2 -> TinyERC3`, 53 steps):
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc3 \
  --backend pytorch-cuda \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --b30-cache ./b30_cache \
  --out-dir ./runs/tiny-erc3-spark

# Run multi-GPU Linux CUDA Stage-4 Dual-Overthinker + K3 DSML Teacher-KL DPO (`TinyERC3 -> TinyERC4`, 46 steps):
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc4 \
  --backend pytorch-cuda \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --b30-cache ./b30_cache \
  --out-dir ./runs/tiny-erc4-spark

# Run multi-GPU Linux CUDA Stage-5 Multimodal mm1_ ViT+Aligner + Brevity Focal DPO (`TinyERC4 -> TinyERC5`, 144 steps, exports Step 120):
python3 scripts/reproduce_from_scratch.py \
  --preset tiny-erc5 \
  --backend pytorch-cuda \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --b30-cache ./b30_cache \
  --out-dir ./runs/tiny-erc5-spark
```

---

## 5. Training Physics & Methodology (`1,091`-Task 24-Rollout Database)

Measuring **`1,091` twenty-four-rollout distributions** (`data/erc1_1214_optimal_trace_length_db.jsonl`, `>25,000` execution-verified Stock `1214` episodes at `effort = 75`, `T = 1.0`, `drop_thinking = False`) shaped the architecture and single-pass `Clean-720` training design:

1. **Pure Single-Pass `L30–37` LoRA (`17,104,896` Active Parameters across `80` Matrices; `80%` Frozen Backbone):** Rank `r = 32`, `lora_alpha = 64.0` (`scale = 2.0`), attached strictly to `5` projections (`wq_a`, `wkv`, `wq_b`, `wo_b`, `shared_experts.w2`) across `L30–37` (`L0–29` and `L38–39` `100%` untouched). Zero recurrent layer looping, zero base-weight surgery, zero speculative-drafter surgery.
2. **Two Opposite Failure Regimes (`L_floor(Q)` vs. Over-Thinking Spirals):**
   Comparing natural-stop `PASS` vs. `FAIL` `<think>` lengths on the *same* prompt (`data/same_question_pass_vs_fail_receipts.json`) shows that blindly picking the shortest passing trace fails on hard problems with a non-zero error rate (`PASS > FAIL`, the **under-thinking floor** `L_floor(Q)`), whereas mastered or exception-dense tasks suffer **over-thinking spirals** (`PASS < FAIL`).
   - **Closed-loop multi-turn tool & CAD tasks** (`mt_multifile_repos`, `mt_tool_workflows`, `mt_solidcraft_cad`) select from the short verified plateau (`<= 4,500t` per turn, `0` tool errors), since tool execution supplies external verification.
   - **Open-loop single-turn competitive code & olympiad math** (`st_comp_code`, `st_comp_math`) select at **`p30`** (`30th` percentile of clean passes above `L_floor(Q)`) paired with **`K2` interior `<think>` + tail Teacher-KL** so internal counterexample falsification is preserved.
3. **What Early Exploratory `WSD` Milestones Taught Us (`||BA||_F ≈ 0.26–0.28`):**
   Exploratory streaming `WSD` (`Warmup–Stable–Decay`) milestones (`T360` and an over-stepped `T540` at `||BA||_F = 0.345`) revealed that (a) pushing teacher-forced validation loss past `||BA||_F ≈ 0.28` begins clipping load-bearing algorithmic verification, (b) chronological streaming tranches skew task difficulty across steps, and (c) auxiliary `--lam-stop` penalties spike warmup gradients and inflate Adam's `v_hat` (`β₂ = 0.999`) by `37.4×`. Retraining **`TinyERC1`** cleanly from zero as our sole official release adapter in one Latin-square stratified `240`-step Cosine pass (`Clean-720`, `||BA||_F = 0.2802`, `val_ruler_45` `ΔNLL = -0.00332`) matched the exploratory `T360` milestone to the decimal place on 475 matched `GPQA Diamond` rollouts (`92.63%` vs. `92.63%`, `10W / 10L`) while guaranteeing deterministic 1-command reproducibility.

---

## 6. Repository Layout

```text
ExamReflex/
├── assets/
│   ├── tinyerc1_hero.jpg                        # Editorial summary graphic for TinyERC1
│   └── tinyerc2_hero.jpg                        # Editorial visual-equation graphic for TinyERC2 (+Goldilocks DPO)
├── checkpoints/
│   ├── tiny-erc5/                               # Official 1214 TinyERC5 Stage-5 Multimodal & Brevity Focal DPO L30-37 r=32 LoRA (sha256: 6198d55a...)
│   ├── tiny-erc4/                               # Official 1214 TinyERC4 Stage-4 Dual-Overthinker Focal DPO L30-37 r=32 LoRA (sha256: f4ac6a4f...)
│   ├── tiny-erc3/                               # Official 1214 TinyERC3 Stage-3 Focal Triplet DPO L30-37 r=32 LoRA (sha256: 87eeb0dc...)
│   ├── tiny-erc2/                               # Official 1214 TinyERC2 Stage-2 Goldilocks DPO L30-37 r=32 LoRA (sha256: 7ba2fd56...)
│   ├── tiny-erc1/                               # Official 1214 TinyERC1 Stage-1 Clean-720 L30-37 r=32 LoRA (sha256: 799ae05d...)
│   └── simple-candidate-1/                      # Appendix (1017): earlier SC1 split sushi/MLX 1-Pass LoRA
├── data/
│   ├── clean720_1214_train.jsonl.gz             # TinyERC1 1214 training set (720 stratified SUP + 240 Stock 1214 RET)
│   ├── tinyerc2_1214_dpo_train.jsonl.gz         # TinyERC2 80-step balanced 50/50 <think>-only DPO set (160 pairs + 80 Stock RET)
│   ├── tinyerc2_1214_dpo_holdout.jsonl.gz       # TinyERC2 11 unseen preference holdout pairs (4 Anti-Rush + 7 Anti-Spiral)
│   ├── tinyerc3_1214_dpo_train.jsonl.gz         # TinyERC3 53-step on-policy focal triplet DPO set (106 pairs + 53 Stock RET)
│   ├── tinyerc3_1214_dpo_holdout.jsonl.gz       # TinyERC3 16 unseen same-prompt preference holdout pairs
│   ├── tinyerc4_1214_dpo_train.jsonl.gz         # TinyERC4 46-step Dual-Overthinker + K3 DSML Teacher-KL DPO set (138 pairs + 46 RET)
│   ├── tinyerc4_1214_dpo_holdout.jsonl.gz       # TinyERC4 20 unseen preference holdout pairs
│   ├── tinyerc5_1214_dpo_train.jsonl.gz         # TinyERC5 144-step Multimodal mm1_ + Brevity + 4-way K3 DPO set (426 pairs + 144 RET)
│   ├── tinyerc5_1214_dpo_holdout.jsonl.gz       # TinyERC5 28 unseen Wave A-D holdout pairs
│   ├── tinyerc5_1214_mm1_images.tar.gz          # TinyERC5 790 clean-room MIT PNGs (<sha256>.png, 1.45 MiB) for MLX & PyTorch ViT+Aligner
│   ├── val_dsml_tool_8_1214.jsonl.gz            # Held-out 8-row pure DSML multi-turn tool validation ruler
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
│       ├── tinyerc2_1214_dpo_manifest.json      # TinyERC2 1214 SHA-256 digests, 50/50 pairing & 6-suite 13-gram seal
│       ├── sc1_goldilocks300_manifest.json      # Appendix (1017): SC1 provenance & filter counts
│       └── sc2_pure_stock_manifest.json         # Appendix (1017): SC2 provenance & filter counts
├── receipts/
│   ├── tiny_erc2_1214/                          # TinyERC2 1214 training receipt, 792-row GPQA outcomes (92.42%), 4-seed LCB & simple evals
│   ├── tiny_erc1_1214/                          # TinyERC1 1214 training receipt, 792-row GPQA outcomes (92.05%), 4-seed LCB & simple evals
│   ├── stock_1214/                              # Unmodified Stock 1214 792-row GPQA outcomes (89.65%) & simple evals summary
│   ├── sc1_1pass/                               # Appendix (1017): SC1 scorecard, loss curve & 198-Q GPQA outcomes
│   └── stock_t1/                                # Appendix (1017): Unmodified Stock 1017 198-Q GPQA outcomes
└── scripts/
    ├── reproduce_from_scratch.py                # 1-command TinyERC1..5 audit & reproduction driver (MLX & CUDA)
    ├── train_exam_reflex_lora.py                # Stage-1 Apple Silicon MLX Boundary-20 single-pass trainer + native exporter
    ├── train_exam_reflex_pytorch.py             # Stage-1 Multi-GPU Linux CUDA PyTorch Boundary-30 reference trainer + ViT/Aligner cacher
    ├── train_tinyerc2_dpo.py                    # Stage-2 Balanced 50/50 <think>-only Goldilocks DPO trainer (MLX & CUDA)
    ├── train_tinyerc3_dpo.py                    # Stage-3 Focal Same-Prompt Triplet DPO trainer (MLX & CUDA)
    ├── train_tinyerc4_dpo.py                    # Stage-4 Dual-Overthinker Focal + K3 DSML Teacher-KL DPO trainer (MLX & CUDA)
    ├── train_tinyerc5_dpo.py                    # Stage-5 Multimodal mm1_ Vision & Brevity Focal DPO trainer (MLX & CUDA)
    ├── export_spark_ds41f_lora.py               # Split core/coda or PyTorch LoRA -> spark-ds41f 80-tensor converter
    ├── score_gpqa_domains.py                    # Official Rein et al. GPQA Domain/Subdomain paired McNemar & bootstrap scorer
    ├── optimal_trace_length_db.py               # 24-rollout Q1..Q4 quartile, L_floor(Q) & regime selector
    ├── exam_reflex_generator.py                 # Uncapped-turn staged 24-try Pure-Stock generator & DB builder
    ├── decontam_13gram.py                       # Exact 13-gram benchmark decontamination filter & verifier
    ├── eval_gpqa_diamond.py                     # Live OpenAI-endpoint GPQA Diamond evaluator (effort=high, temp=1.0)
    ├── filter_goldilocks.py                     # Appendix (1017): two-sided Goldilocks band & empty-think guard
    └── verify_repo_hygiene.py                   # Automated SHA-256, dataset audit, hygiene & 11-script self-test suite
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
- **Upstream Acknowledgements:** Built with huge gratitude on **[Christopher Owen](https://github.com/christopherowen)**'s [`spark-ds41f`](https://github.com/christopherowen/spark-ds41f) ([PR #1441](https://github.com/christopherowen/spark-ds41f/pull/1441)), **[Jason Titus](https://github.com/jasontitus)**'s [`mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) ([PR #11](https://github.com/jasontitus/mlx-stq-trainer/pull/11)) & [`dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval), and **[`beamivalice/sushi`](https://github.com/beamivalice/sushi)**.
- **Contributors:** Huge thanks to **[Erick Murillo (`@erickmsoftware`)](https://github.com/erickmsoftware)** ([PR #1](https://github.com/JordiPosthumus/ExamReflex/pull/1)) for fixing the PyTorch `Boundary-30` DPO KL cache/train parity across Stages 2–5, wiring `K3` turn-spanning DSML Teacher-KL parity, adding `TinyERC5` `mm1_` multimodal keying & cooled Step-120 export support, and contributing lossless chunked FP32 `log_softmax`.
