<a name="简体中文"></a>

# 评测成绩

**简体中文** · [English](#english)

本页汇总三教师 `Latent-MOPD`（学生模型 `DeepSeek-R1-Distill-Qwen-1.5B`，训练 `seed=42`）的开发集选型记录与历史 **Step 70** 九项基准成绩。所有数值均来自仓库内可校验的结构化账本 [`reports/latent_mopd_three_closeout_20261121/scores.json`](../reports/latent_mopd_three_closeout_20261121/scores.json) 与原始收尾说明 [`reports/latent_mopd_three_closeout_20261121/README.md`](../reports/latent_mopd_three_closeout_20261121/README.md)（由 `python tools/verify_repository.py` 校验结构与算术自洽性）。

## 1. 开发集断点选型（Steps 60 / 70 / 80）

62 步正式训练后派生续训至 80 步。每域 32 题初筛（共 96 题）中，60、70、80 步三域等权均值分别为 **72.92%**（截断 `2/8/3`）、**72.92%**（截断 `1/8/2`）和 **68.75%**（截断 `2/8/4`）。随后在固定开发集上对 Step 60 与 Step 70 做配对比较：

| 开发集 | 题数 | Step 60 | Step 70 | 差值（70 − 60） | 配对 95% Bootstrap CI | 备注 |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `math_dev`（复核后） | 256 | 82.42% (211/256) | **87.50%** (224/256) | **+5.08 pp** | `[+0.78, +9.38]` | 精确双侧 McNemar $p=0.0410$；截断 `34 -> 20` |
| `math_dev`（双方未截断） | 215 | 94.88% (204/215) | **95.81%** (206/215) | +0.93 pp | `[-1.86, +3.72]` | 精确双侧 McNemar $p=0.7539$ |
| `code_dev`（Docker） | 128 | **57.03%** (73/128) | 56.25% (72/128) | −0.78 pp | `[-8.59, +7.03]` | 截断 `38 -> 37` |
| `logic_dev`（Strict=1.0） | 128 | **64.84%** (83/128) | 63.28% (81/128) | −1.56 pp | `[-9.38, +6.25]` | 生成种子 `42430021`；截断 `14 -> 9` |

综合数学开发集提升与更低的截断率，选定 **Step 70** 用于九项基准最终评测。

## 2. 九项基准最终成绩（Step 70）

所有本地采样均使用 `top_p=0.95`；论文 Base 与论文 62 步数值引自 [Latent-MOPD 表 1](https://arxiv.org/html/2610.02381v1#S4.T1) 作为外部参考。

| 领域 | 基准 | 计分规模（$n \times k$） | 采样参数（$T$, `max_tokens`） | 截断数 | 论文 Base | 论文 62 步 | 本地 70 步原始 | 本地 70 步复核 | 诊断重测 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 数学 | AIME24 | $30 \times 16 = 480$ | $0.7$, `31744` | 5 | 29.2 | 50.8 | **50.42** | 50.42 | — |
| 数学 | AIME25 | $30 \times 16 = 480$ | $0.6$, `31744` | 3 | 21.9 | 36.9 | **36.88** | 37.08 | — |
| 数学 | Minerva | $272 \times 4 = 1088$ | $0.7$, `31744` | 1 | 29.9 | 36.3 | **38.60** | 39.15 | — |
| 代码 | MBPP | $378 \times 2 = 756$ | $0.7$, `16384` | 28 | 54.4 | 65.7 | 16.40 | 24.21 | **70.90** (536/756) |
| 代码 | MBPP+ | $378 \times 2 = 756$ | $0.7$, `16384` | 28 | 45.2 | 55.7 | 14.55 | 20.37 | **58.60** (443/756) |
| 代码 | LiveCodeBench-e | $67 \times 4 = 268$ | $0.6$, `16384` | 62 / 660 | 51.1 | 73.1 | 70.90 | 70.90 | **73.13** (196/268) |
| 逻辑 | BBH | $1080 \times 1 = 1080$ | $0.7$, `8192` | 15 | 39.9 | 66.3 | **68.15** | 68.15 | — |
| 逻辑 | MuSR | $750 \times 1 = 750$ | $0.7$, `8192` | 1 | 46.4 | 52.4 | 50.40 | 50.40 | **51.07** (383/750) |
| 逻辑 | Reasoning Gym | $925 \times 1 = 925$ | $0.7$, `16384` | 2 | 24.6 | 52.4 | **70.52** | 70.86 | — |

## 3. 评测口径与适用范围

- **诊断重测与自建题集说明**：
  - `MBPP` / `MBPP+`：针对推理输出与函数签名调整提示并提取完整函数后，在同一 EvalPlus `0.3.1` Docker 沙箱重测通过 `536/756` 与 `443/756`。
  - `LiveCodeBench-e`：原始生成覆盖 `165 × 4 = 660` 条（截断 `62` 条），按官方时间窗计分 `67 × 4 = 268` 条；明确接口与完整程序提交提示后重测通过 `196/268`。
  - `MuSR`：重跑 `250` 道物品追踪题（`115/250`）并沿用其余 `500` 道同权重原始输出（`268/500`），合计 `383/750`。
  - `Reasoning Gym`：原论文未公开逐题清单，本地按 `reasoning-gym==0.1.19`（`seed=4242`）重建 `925` 道去重题，其中 `621/925`（`67.14%`）满分、部分分贡献 `3.39 pp`，仅作并列参考。
- **归因与审计边界**：论文 Base 与 62 步分数为跨来源参考，本项目未在同一本地协议下重跑三教师 `Base` / `token-only` / `last-3` 消融，因此不单独归因隐状态对齐通道的因果贡献。公开仓库包含可运行的三域开发集评测与 Docker 候选评分（详见 [评测说明](latent_mopd_three_final_evaluation.md)），不含九项外部基准生成脚本；本地归档的 Step 70 权重副本缺失原始封存 `checkpoint_manifest.json`，权重到历史分数的第三方哈希链仍存在明确审计缺口。

---

<a name="english"></a>

# Results

[简体中文](#简体中文) · **English**

This page summarizes development-set checkpoint selection and historical **Step 70** nine-benchmark results for Three-Teacher `Latent-MOPD` (student `DeepSeek-R1-Distill-Qwen-1.5B`, training `seed=42`). Every figure matches the verified ledger in [`reports/latent_mopd_three_closeout_20261121/scores.json`](../reports/latent_mopd_three_closeout_20261121/scores.json) and the original closeout note [`reports/latent_mopd_three_closeout_20261121/README.md`](../reports/latent_mopd_three_closeout_20261121/README.md) (checked by `python tools/verify_repository.py`).

## 1. Dev Checkpoint Selection (Steps 60 / 70 / 80)

After extending the 62-step run to 80 steps, an initial 32-item/domain screen (96 items total) gave equal-weight macro means of **72.92%** at Step 60 (truncations `2/8/3`), **72.92%** at Step 70 (truncations `1/8/2`), and **68.75%** at Step 80 (truncations `2/8/4`). Paired evaluation on the fixed dev sets compared Step 60 and Step 70:

| Dev Suite | Items | Step 60 | Step 70 | Delta (70 − 60) | Paired 95% Bootstrap CI | Notes |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `math_dev` (reviewed) | 256 | 82.42% (211/256) | **87.50%** (224/256) | **+5.08 pp** | `[+0.78, +9.38]` | Exact two-sided McNemar $p=0.0410$; truncations `34 -> 20` |
| `math_dev` (both finished) | 215 | 94.88% (204/215) | **95.81%** (206/215) | +0.93 pp | `[-1.86, +3.72]` | Exact two-sided McNemar $p=0.7539$ |
| `code_dev` (Docker) | 128 | **57.03%** (73/128) | 56.25% (72/128) | −0.78 pp | `[-8.59, +7.03]` | Truncations `38 -> 37` |
| `logic_dev` (Strict=1.0) | 128 | **64.84%** (83/128) | 63.28% (81/128) | −1.56 pp | `[-9.38, +6.25]` | Generator seed `42430021`; truncations `14 -> 9` |

**Step 70** was selected for final nine-benchmark scoring based on the `math_dev` gain and fewer truncations.

## 2. Nine-Benchmark Final Results (Step 70)

All local runs used `top_p=0.95`. Paper Base and Paper Step 62 values are external references from [Latent-MOPD Table 1](https://arxiv.org/html/2610.02381v1#S4.T1).

| Domain | Benchmark | Scored ($n \times k$) | Sampling ($T$, `max_tokens`) | Truncated | Paper Base | Paper Step 62 | Local Step 70 Original | Local Step 70 Review | Diagnostic Retest |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Math | AIME24 | $30 \times 16 = 480$ | $0.7$, `31744` | 5 | 29.2 | 50.8 | **50.42** | 50.42 | — |
| Math | AIME25 | $30 \times 16 = 480$ | $0.6$, `31744` | 3 | 21.9 | 36.9 | **36.88** | 37.08 | — |
| Math | Minerva | $272 \times 4 = 1088$ | $0.7$, `31744` | 1 | 29.9 | 36.3 | **38.60** | 39.15 | — |
| Code | MBPP | $378 \times 2 = 756$ | $0.7$, `16384` | 28 | 54.4 | 65.7 | 16.40 | 24.21 | **70.90** (536/756) |
| Code | MBPP+ | $378 \times 2 = 756$ | $0.7$, `16384` | 28 | 45.2 | 55.7 | 14.55 | 20.37 | **58.60** (443/756) |
| Code | LiveCodeBench-e | $67 \times 4 = 268$ | $0.6$, `16384` | 62 / 660 | 51.1 | 73.1 | 70.90 | 70.90 | **73.13** (196/268) |
| Logic | BBH | $1080 \times 1 = 1080$ | $0.7$, `8192` | 15 | 39.9 | 66.3 | **68.15** | 68.15 | — |
| Logic | MuSR | $750 \times 1 = 750$ | $0.7$, `8192` | 1 | 46.4 | 52.4 | 50.40 | 50.40 | **51.07** (383/750) |
| Logic | Reasoning Gym | $925 \times 1 = 925$ | $0.7$, `16384` | 2 | 24.6 | 52.4 | **70.52** | 70.86 | — |

## 3. Evaluation Protocols and Scope Limits

- **Diagnostic retests and reconstructed sets**:
  - `MBPP` / `MBPP+`: With a reasoning-aware prompt and complete function extraction, the same Step 70 weights passed `536/756` and `443/756` in the identical EvalPlus `0.3.1` Docker sandbox.
  - `LiveCodeBench-e`: `165 × 4 = 660` answers were generated (`62` truncated) and `67 × 4 = 268` date-filtered items were scored; clarifying the starter/stdio submission prompt raised the score to `196/268`.
  - `MuSR`: Re-running the `250` object-placement items (`115/250`) while reusing the `500` original outputs on the remaining subsets (`268/500`) yielded `383/750`.
  - `Reasoning Gym`: Because the paper's exact item manifest was not released, the local score uses a deterministic `925`-item `reasoning-gym==0.1.19` reconstruction (`seed=4242`), combining `621/925` (`67.14%`) full credit with `3.39 pp` partial credit.
- **Attribution and audit boundaries**: Paper Base and Step 62 values are cross-source references; a local matched-protocol `Base` vs. `token-only` vs. `last-3` ablation was not run, so these results do not isolate the causal effect of hidden-state supervision alone. This repository ships runnable three-domain dev evaluation and Docker code scoring (see [evaluation guide](latent_mopd_three_final_evaluation.md)), not an external nine-benchmark generation harness. Because the archived local Step 70 weight copy lacks its original sealed `checkpoint_manifest.json`, third-party verification of the historical weight-to-score hash chain remains an explicit audit gap.
