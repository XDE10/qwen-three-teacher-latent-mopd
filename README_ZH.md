<div align="center">

# Qwen Three-Teacher Latent-MOPD

**面向 `DeepSeek-R1-Distill-Qwen-1.5B` 的单卡三教师（数学 + 代码 + 逻辑）在线隐状态策略蒸馏**

[English](README.md) | **简体中文**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10--3.13-green.svg)](pyproject.toml)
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
| **学生**（全参数 BF16） | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` |
| **数学教师**（冻结） | `hbx/JustRL-DeepSeek-1.5B` | `0637e4096c789c67f9eecbe8355e0bdeddede1c2` |
| **代码教师**（冻结） | `Fate-Zero/Archer2.0-Code-1.5B-Preview` | `db1e1ff9f3c36f7177f3896358ce26edeb62ce56` |
| **逻辑教师**（冻结） | `nvidia/Nemotron-Research-Reasoning-Qwen-1.5B` | `a8e647c7a46f04e84ce732d6fa3fa627ba343b8d` |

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

正式训练需要**一张支持 BF16 的 CUDA GPU**（完整 16K 正式配置在单张 96 GB 显存 GPU 上四模型常驻实测；显存更小的卡可调低 `--rollout-batch` 或 `--max-new-tokens`）。所有权重与公开数据集均直接从锁定的 Hugging Face / GitHub Releases 下载，无任何私有路径硬编码。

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

同一输出目录中断恢复时直接加 `--resume`；若需在完成 62 步后以独立派生身份延长训练预算（例如 `62 -> 80` 步且完整保留父断点、优化器矩与 RNG 状态），使用 [`scripts/continue_latent_mopd_three.py`](scripts/continue_latent_mopd_three.py)（详见 [docs/latent_mopd_three_continuation.md](docs/latent_mopd_three_continuation.md)）。

### 4. 三域开发集评测与 Docker 沙箱代码评分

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

在 60、70、80 步三域配对开发集筛选中，**70 步**在完整 256 题 `math_dev` 上相对 60 步取得统计显著的 **+5.08 pp** 净提升（McNemar exact $p = 0.0410$）且三域截断更少，因此选定 **70 步**执行九项终评。

下表对比**论文公开参考值**（[Table 1](https://arxiv.org/html/2610.02381v1#S4.T1)）与本地 **70 步**表现；原始分与使用同一份校验权重的改提示重测分分别透明列示：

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
