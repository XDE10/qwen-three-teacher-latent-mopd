<a name="english"></a>

# Qwen Three-Teacher Latent-MOPD

[English](#english) · [简体中文](#简体中文)

[![CI](https://github.com/XDE10/qwen-three-teacher-latent-mopd/actions/workflows/ci.yml/badge.svg)](https://github.com/XDE10/qwen-three-teacher-latent-mopd/actions/workflows/ci.yml)
[![Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

A single-GPU implementation of the same-family last-three-layer recipe from [Latent-MOPD Table 1](https://arxiv.org/html/2610.02381v1#S4.T1). The student generates responses online. Each batch is routed to one frozen math, code, or logic teacher, which scores the same token sequence. Training combines Top-16 token advantages and last-three-layer hidden-state alignment. Inference loads only the 1.5B student.

## Run the CPU demo

Install Python 3.11–3.13 (3.12 recommended), then run from the repository root. The first setup needs internet access for Python packages.

```sh
git clone --depth 1 https://github.com/XDE10/qwen-three-teacher-latent-mopd.git
cd qwen-three-teacher-latent-mopd
python scripts/quickstart.py --mode demo
```

For a downloaded ZIP, unpack it and run the last command from the extracted root. The launcher creates `.venv` when needed and runs repository checks plus one real backward pass and AdamW update on a tiny Qwen2 model. Success ends with `1 passed` and a Quickstart success message. No model downloads or GPU are required for this demo.

## Train on a GPU

Use Linux or WSL2, one BF16-capable NVIDIA GPU, `curl`, and network access to the pinned public sources. The historical 16K run used a single 96 GB GPU. The training guide lists the model revisions and hardware considerations.

```sh
python scripts/quickstart.py --mode install-cuda --cuda-tag cu128
python scripts/quickstart.py --mode cuda-check
python scripts/quickstart.py --mode prepare
python scripts/quickstart.py --mode smoke
```

Use `python scripts/quickstart.py --mode train` for the 62-step recipe. Before running direct `python -m …` commands, activate the virtual environment or invoke its interpreter explicitly.

- [Training, pinned models, and student inference](docs/latent_mopd_three.md)
- [Checkpoint recovery and derived continuation](docs/latent_mopd_three_continuation.md)
- [Dev evaluation and Docker-only code scoring](docs/latent_mopd_three_final_evaluation.md)

## Results and scope

The four pinned 1.5B models passed a nine-step G4 smoke with one response per update and a 32-token cap, including checkpoint verification, process restart at Step 3, and continuation from Step 6 to Step 9. Two real Docker scoring processes also retained both suites in one results directory. [Acceptance and regression checks](https://github.com/XDE10/qwen-three-teacher-latent-mopd/pull/9)

Historical Step 70 scored **50.42% on AIME24** and **36.88% on AIME25**. The historical report keeps original scores and prompt-adjusted retests separate. Paper scores are external references, and the local comparison does not isolate the effect of hidden-state supervision. The repository includes dev evaluation and Docker candidate scoring. The external nine-benchmark generation harness remains outside this repository. [Historical scores](reports/latent_mopd_three_closeout_20261121/README.md) · [Experiment report](docs/EXPERIMENT_REPORT.md)

## Contribute

See the [repository guide](docs/README.md), [contributing guide](.github/CONTRIBUTING.md), [code of conduct](.github/CODE_OF_CONDUCT.md), and [security policy](.github/SECURITY.md). Cite the [original paper](https://arxiv.org/abs/2610.02381) and this repository when using the implementation. The repository code is under [Apache 2.0](LICENSE).

<a name="简体中文"></a>

# Qwen 三教师 Latent-MOPD

[English](#english) · [简体中文](#简体中文)

单卡复现 [Latent-MOPD 论文表 1](https://arxiv.org/html/2610.02381v1#S4.T1) 的同族后三层方案。学生在线生成回答，每批数据路由到数学、代码或逻辑领域的一位冻结教师。教师对同一串 token 打分，训练联合使用 Top-16 候选优势与最后三层隐状态对齐。推理只加载一个 1.5B 学生。

## 下载后运行 CPU 示例

安装 Python 3.11–3.13，推荐 3.12。首次安装 Python 依赖需要联网。以下命令在仓库根目录执行。

```sh
git clone --depth 1 https://github.com/XDE10/qwen-three-teacher-latent-mopd.git
cd qwen-three-teacher-latent-mopd
python scripts/quickstart.py --mode demo
```

下载 ZIP 的用户解压后，在解压目录执行最后一条命令。启动器会按需创建 `.venv`，检查仓库完整性，并在微型 Qwen2 上执行一次真实反向传播和 AdamW 更新。看到 `1 passed` 和 Quickstart 成功提示即完成。这一步无需下载模型权重或使用 GPU。

## 单卡 GPU 训练

使用 Linux 或 WSL2、单张支持 BF16 的 NVIDIA GPU 和 `curl`，并能访问固定版本的公开资源。历史 16K 正式训练使用单张 96 GB GPU。模型版本和显存说明见训练指南。

```sh
python scripts/quickstart.py --mode install-cuda --cuda-tag cu128
python scripts/quickstart.py --mode cuda-check
python scripts/quickstart.py --mode prepare
python scripts/quickstart.py --mode smoke
```

正式 62 步训练使用 `python scripts/quickstart.py --mode train`。直接执行 `python -m …` 前，先激活虚拟环境或显式使用它的 Python。

- [训练、固定模型版本与学生推理](docs/latent_mopd_three.md)
- [断点恢复与派生续训](docs/latent_mopd_three_continuation.md)
- [开发集评测与 Docker 沙箱评分](docs/latent_mopd_three_final_evaluation.md)

## 结果与适用范围

四个固定版本的真实 1.5B 模型在 G4 上通过了九步短程验收，每步一条响应、生成上限 32 token，覆盖 checkpoint 校验、从第 3 步重启恢复和第 6 至第 9 步派生续训。两个真实 Docker 评分进程并发向同一目录保存了两套结果。[验收和回归记录](https://github.com/XDE10/qwen-three-teacher-latent-mopd/pull/9)

历史 Step 70 的 AIME24 原始分为 **50.42%**，AIME25 为 **36.88%**。报告分别列出原始分和改提示后的重测分。论文分数作为外部参考，现有本地结果无法单独归因于隐状态对齐。仓库提供开发集评测和 Docker 候选评分，历史九项基准的完整生成流程留在外部归档。[历史分数](reports/latent_mopd_three_closeout_20261121/README.md) · [实验报告](docs/EXPERIMENT_REPORT.md)

## 贡献与许可

参见[目录和执行入口](docs/README.md)、[贡献指南](.github/CONTRIBUTING.md)、[行为准则](.github/CODE_OF_CONDUCT.md)和[安全政策](.github/SECURITY.md)。使用本实现时请引用[原论文](https://arxiv.org/abs/2610.02381)及本仓库。项目代码采用 [Apache 2.0](LICENSE) 许可。
