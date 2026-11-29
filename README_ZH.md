<div align="center">

# Qwen Three-Teacher Latent-MOPD

**面向 `DeepSeek-R1-Distill-Qwen-1.5B` 的单卡三教师（数学 + 代码 + 逻辑）在线隐状态策略蒸馏**

[English](README.md) | **简体中文**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11--3.13-green.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-ee4c2c.svg)](requirements/cuda.txt)
[![Paper](https://img.shields.io/badge/arXiv-2610.02381-b31b1b.svg)](https://arxiv.org/html/2610.02381v1)

</div>

---

## 项目简介

**Qwen Three-Teacher Latent-MOPD** 是论文 [Latent-MOPD (arXiv:2610.02381, Table 1)](https://arxiv.org/html/2610.02381v1#S4.T1) 同家族 **last-3 路线**的开源单卡独立复现。

本项目使用数学、代码、逻辑三位冻结的 1.5B 专职教师，对单一 **`DeepSeek-R1-Distill-Qwen-1.5B`** 学生模型进行全参数在线策略蒸馏：学生在线生成回答，当步对应域教师在同一串 token ID 上给出分布与隐状态监督，联合优化 **Top-16 候选优势**与**最后三层归一化隐状态对齐**（按单教师更新次数线性 Crossfade）。**推理与部署阶段仅需加载单个 1.5B 学生模型。**

```mermaid
flowchart LR
    P["已批准领域题目<br/>(数学 / 代码 / 逻辑)"] --> S["学生在线生成<br/>DeepSeek-R1-Distill-Qwen-1.5B<br/>每步 32 题 x 4 回答 (<=16K)"]
    S --> T["路由至对应冻结 1.5B 教师<br/>(原样直传学生 Token IDs)<br/>151,665 共同词表支持"]
    T --> L1["Top-16 候选优势<br/>(全支持对数概率差 / 步标准差)"]
    T --> L2["最后三层隐状态对齐<br/>(L2 归一化层 MSE)"]
    L1 --> U["按教师更新次数 Crossfade<br/>(0->10 步) + 单次 AdamW 更新"]
    L2 --> U
```

### 固定模型与 Revision（共享 151,665 连续词表 ID）

| 角色 | Hugging Face 模型 | 锁定 Revision |
| :--- | :--- | :--- |
| **学生**（FP32 参数 + BF16 CUDA autocast） | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` |
| **数学教师**（冻结 BF16） | `hbx/JustRL-DeepSeek-1.5B` | `0637e4096c789c67f9eecbe8355e0bdeddede1c2` |
| **代码教师**（冻结 BF16） | `Fate-Zero/Archer2.0-Code-1.5B-Preview` | `db1e1ff9f3c36f7177f3896358ce26edeb62ce56` |
| **逻辑教师**（冻结 BF16） | `nvidia/Nemotron-Research-Reasoning-Qwen-1.5B` | `a8e647c7a46f04e84ce732d6fa3fa627ba343b8d` |

---

## 下载后一键跑通（纯 CPU，无需 GPU）

克隆仓库或下载 ZIP 解压后，只需**一条命令**即可完成环境自动准备（若当前环境尚未装核心依赖则自动创建 `.venv`）、仓库完整性检查，并在微型 Qwen2 模型上跑通真实训练器的一次完整反向传播与 AdamW 更新：

```bash
git clone --depth 1 https://github.com/XDE10/qwen-three-teacher-latent-mopd.git
cd qwen-three-teacher-latent-mopd

python scripts/quickstart.py
```

或使用 `Makefile`：

```bash
make demo   # 校验仓库 + 在 CPU 跑通一次真实训练器反向与 AdamW 更新
make test   # 运行完整 CPU 回归测试 + 编译检查 + 防硬编码检查
```

看到 **`1 passed`** 即表明核心训练链路、Top-16 + Last-3 联合损失与优化器更新已在你的机器上跑通。

---

## 完整单卡 GPU 复现流程

正式训练需要**一张支持 BF16 的 CUDA GPU**（完整 16K 正式配置在单张 96 GB 显存 GPU 上四模型常驻实测；调低 `--rollout-batch` 仅直接降低 rollout 生成阶段并发，四模型常驻、FP32 学生参数、AdamW 状态以及 `PACK_TOKENS=24576` / 16 响应训练微批边界仍保持不变，调低 `--max-new-tokens` 则会改变实验预算，更低显存上限尚未实测验证）。所有权重与公开数据集均直接从锁定的 Hugging Face / GitHub Releases 下载并校验摘要，无任何私有路径硬编码（本地权重缓存齐全时 `stage_weights()` 会直接复用本地字节，但当前仍会先向 Hugging Face 请求元数据核验，纯离线续训尚待验证）。

### 1. 安装 CUDA 环境

```bash
python scripts/quickstart.py --mode install-cuda --cuda-tag cu128
python scripts/quickstart.py --mode cuda-check
```

<details>
<summary>手动安装命令</summary>

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/cuda.txt
python -m pip install --no-deps -e .
```

</details>

### 2. 词表审计与一键数据构建

一条命令完成四模型词表连续性审计（151,665 token）、EvalPlus 官方基准恢复、三域锁定数据集下载去重与防泄漏过滤，并生成 `runs/latent_mopd_three/release/manifest.json`：

```bash
python scripts/quickstart.py --mode prepare
```

> 如需严格两步人工审核清单，可先执行 `python -m scripts.prepare_latent_mopd_three build`，审阅后再用 `approve --candidate-sha256 <SHA256> --approver <姓名> --note <说明>` 签发。详见 [docs/latent_mopd_three.md](docs/latent_mopd_three.md)。

### 3. GPU 冒烟测试与 62 步正式训练

```bash
# 6 步 GPU 冒烟（完整覆盖前 3 步纯隐状态 + 后 3 步混合损失）
python scripts/quickstart.py --mode smoke

# 62 步正式全参训练（32 题 x 4 回答，上限 16,384 新 token，lr=1e-5）
python scripts/quickstart.py --mode train
```

同一输出目录中断恢复时直接加 `--resume`；若需在完成 62 步后以独立派生身份延长训练预算（例如 `62 -> 80` 步且完整保留父断点、优化器矩与 RNG 状态），使用 [`scripts/continue_latent_mopd_three.py`](scripts/continue_latent_mopd_three.py) 并传入 `--pin-steps 70` 防止滚动清理删除 Step 70（仅需复现 Step 70 时可直接 `--stop-at-step 70`，详见 [docs/latent_mopd_three_continuation.md](docs/latent_mopd_three_continuation.md)）。

### 4. 三域开发集评测与 Docker 沙箱代码评分

> **虚拟环境提示**：`scripts/quickstart.py` 会将依赖安装到 `.venv`，但不会替当前 shell 激活它。切换到下方直接执行 `python -m ...` 命令前，请先激活 `.venv`（Linux/WSL/macOS：`source .venv/bin/activate`；Windows PowerShell：`.\.venv\Scripts\Activate.ps1`；Windows CMD：`.venv\Scripts\activate.bat`），或直接调用对应解释器（POSIX 用 `.venv/bin/python -m ...`，Windows 用 `.\.venv\Scripts\python.exe -m ...`；若使用了 `--use-current-python` 可跳过）。

```bash
# GPU 生成三域开发集候选（省略 --checkpoint 可测 Base R1）
python -m scripts.evaluate_latent_mopd_three_dev \
  --manifest runs/latent_mopd_three/release/manifest.json \
  --checkpoint runs/formal/latent_mopd_three_latent/checkpoint-62 \
  --output-dir runs/dev/step62

# 代码候选强制在本地 Docker 容器内评分（严禁在宿主直接执行模型生成代码）
docker pull python:3.8-slim-bookworm
CODE_IMG=$(docker image inspect --format '{{.Id}}' python:3.8-slim-bookworm)
python -m scripts.score_code_local_v3 runs/dev/step62 \
  --suites code_dev --code-image "$CODE_IMG" --scores-root runs/scores
```

完整评测规格与 EvalPlus Docker 构建说明见 [docs/latent_mopd_three_final_evaluation.md](docs/latent_mopd_three_final_evaluation.md)。

---

## 核心实验成绩（70 步九项最终基准评测）

三域去重候选池规模为 `5,952 × 3`，其中 62 步正式训练实际消耗 **1,984 道 prompt / 7,936 条 rollout**（至 70 步共消耗 **2,240 道 prompt / 8,960 条 rollout**）。在 60、70、80 步三域配对开发集选型中：32 题/域小筛上 60 步与 70 步持平（`72.92%` vs. `72.92%`，70 步截断更少）；扩样至 256 题 `math_dev` 后 **70 步**相对 60 步净增 **+5.08 pp**（本次数学开发集配对选型结果，McNemar exact $p = 0.0410$），而 `code_dev` 与 `logic_dev` 配对 95% 区间均跨零，综合选定 **70 步**执行九项终评。

下表对比**论文公开参考值**（[Table 1](https://arxiv.org/html/2610.02381v1#S4.T1)，论文主表汇报最终 **62 步**）与本地开发集选出的 **70 步**表现；原始分与使用同一份校验权重的改提示重测分分别透明列示。MBPP/MBPP+ 的 `378×2` 为**每题两次生成估计 pass@1**，MuSR 重测分（`51.07%`，`383/750`）仅重跑了 **250 道物品追踪题**，另 500 道沿用原输出。

| 领域 | 基准测试 | 论文 Base | 论文 62 步 | 本地 70 步（原始分） | 本地 70 步（改提示重测） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **数学** | AIME24 ($30\times16$) | 29.2 | 50.8 | **50.42** | — |
| **数学** | AIME25 ($30\times16$) | 21.9 | 36.9 | **36.88** | — |
| **数学** | Minerva ($272\times4$) | 29.9 | 36.3 | **38.60** | — |
| **代码** | MBPP ($378\times2$) | 54.4 | 65.7 | 16.40 | **70.90** *(536/756)* |
| **代码** | MBPP+ ($378\times2$) | 45.2 | 55.7 | 14.55 | **58.60** *(443/756)* |
| **代码** | LiveCodeBench-e ($67\times4$) | 51.1 | 73.1 | 70.90 | **73.13** *(196/268)* |
| **推理** | BBH ($1080\times1$) | 39.9 | 66.3 | **68.15** | — |
| **推理** | MuSR ($750\times1$) | 46.4 | 52.4 | 50.40 | **51.07** *(383/750)* |
| **推理** | Reasoning Gym ($925\times1$) | 24.6 | 52.4 | **70.52** *(本地重建参考)* | — |

- 机器可读分母、采样参数、复判与重测详情见 [reports/latent_mopd_three_closeout_20261121/README.md](reports/latent_mopd_three_closeout_20261121/README.md) 与 [scores.json](reports/latent_mopd_three_closeout_20261121/scores.json)。
- 完整算法公式、三代路线演进（含历史 Qwen2.5 双教师 OPD-v3 与双域 R1 探索）及一线工程踩坑复盘见 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md)。

### 证据范围、局限性与后续计划

- **仓库可执行范围 vs. 历史终评回执**：本公开仓库完整提供数据构建、单卡训练/派生续训、三域开发集评测，以及 Docker 沙箱代码评分（`code_dev` 与外部 EvalPlus 单/多样本候选）。上表 Step 70 的九项基准成绩属于**历史收尾归档结果**（已通过结构与内部算术自洽校验并记录源回执哈希），公开仓库不包含九项外部基准的推理生成 harness；且历史归档的本地 Step 70 权重副本缺少原始封存 `checkpoint_manifest.json`，第三方尚无法仅凭该副本独立重建权重到评分的完整哈希链。
- **研究归因与选型边界**：表中论文 Base 与论文 62 步为跨来源公开参考值，本项目未在本地同一协议下重跑三教师 `Base` / `token-only` / `last-3 latent` 消融对照，因此结果说明单卡独立复现可达到近论文水准，不宣称单独因果隔离了 latent 通道净增益。Step 70 相对 Step 60 的选型依据主要来自 `math_dev`（`211/256 -> 224/256`，截断 `34 -> 20`；双方均完成题为 `204/215 -> 206/215`），`code_dev` 与 `logic_dev` 配对区间均跨零。Reasoning Gym（`70.52%`）为本地 925 题重建验证器均分（`621/925` 满分 + `3.39 pp` 部分分），MBPP/MBPP+ 则体现出对推理提示词与代码提取协议的高度敏感性。
- **后续工作（P1）**：（1）研究后续：同协议对比本地 `Base`、`token-only` 与 `last-3`（均取 Step 62 与 70），并做 MBPP 提示×提取 `2×2` 对照（每套提示生成一次复用输出），按需在新建封存权重上重跑九项终评；（2）工程后续：设计支持跨机迁移且仍可防篡改核验的相对路径 `run_identity` 与显式路径映射校验。

---

## 目录结构

```text
.
├── README.md                    # 英文首页（默认）
├── README_ZH.md                 # 简体中文完整文档
├── AGENTS.md                    # 面向外部 AI Agent 的标准化操作手册
├── LICENSE                      # Apache License 2.0 协议
├── CONTRIBUTING.md              # 贡献指南与核心不变量
├── pyproject.toml               # PEP 621 包配置与 CLI 入口
├── Makefile                     # 常用一键任务封装
├── requirements/                # cpu.txt 与 cuda.txt 锁定依赖
├── configs/                     # 提示词渲染契约
├── src/
│   ├── training/                # 三教师 Latent-MOPD 训练器、rollout、运行时与缓存
│   ├── losses/                  # Top-16 候选优势与最后三层隐状态对齐
│   ├── teachers/                # 单模板直传契约与词表审计
│   ├── data/                    # 批准输入门禁、防泄漏去重、Docker 代码沙箱
│   └── evaluation/              # Math-Verify、代码判题注册表与 EvalPlus 接入
├── scripts/
│   ├── quickstart.py            # 跨平台一键安装、验证与训练启动器
│   ├── prepare_latent_mopd_three.py
│   ├── evaluate_latent_mopd_three_dev.py
│   ├── score_code_local_v3.py   # Docker 沙箱本地代码评分入口
│   ├── continue_latent_mopd_three.py
│   ├── restore_official_benchmarks.py
│   └── docker/                  # EvalPlus v0.3.1 Dockerfile
├── data/                        # 运行必需的固定评测集与代码判题注册表
├── tests/                       # CPU 单元与契约回归测试
├── tools/verify_repository.py   # 社区文件、摘要校验与防硬编码守卫
├── docs/                        # 架构、训练、续训、评测及完整实验报告
└── reports/                     # 70 步终评结果与结构化回执
```

---

## 给 AI Agent 的指引

如果你是通过 AI 编程助手（Codex / Claude Code / Cursor / Antigravity 等）来克隆、配置环境、下载权重、运行训练或部署评测，请先阅读 **[AGENTS.md](AGENTS.md)**。

## 引用

如果你使用了本代码或复现结果，请引用原论文与本仓库：

```bibtex
@article{latent_mopd_2026,
  title   = {Latent-MOPD: Multi-Teacher On-Policy Distillation via Latent Alignment},
  journal = {arXiv preprint arXiv:2610.02381},
  year    = {2026},
  url     = {https://arxiv.org/html/2610.02381v1}
}
```

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 开源。
