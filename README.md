<a name="简体中文"></a>

# Qwen 三教师 Latent-MOPD

**简体中文** · [English](#english)

[![MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

单卡复现 [Latent-MOPD 论文表 1](https://arxiv.org/html/2610.02381v1#S4.T1) 的同族后三层方案。学生在线生成回答，每批数据路由到数学、代码或逻辑领域的一位冻结教师。教师对同一串 token 打分，训练联合使用 Top-16 候选优势与最后三层隐状态对齐。推理只加载一个 1.5B 学生。

## 结果

- **开发集选型。** 从 62 步派生续训至 80 步后，Step 70 在 256 道固定数学开发集上达到 **87.50%（224/256）**，高于 Step 60 的 **82.42%（211/256）**（精确双侧 McNemar $p=0.0410$，截断由 34 题降至 20 题）；代码与逻辑 128 题配对区间均跨零。
- **历史 Step 70 记录。** 原始评测在 **AIME24（30×16）达到 50.42%**、**AIME25（30×16）达到 36.88%**、**BBH（1080×1）达到 68.15%**；代码基准对推理输出与接口提示敏感（MBPP 378×2 原始提示为 16.40%，调整推理提示与完整函数提取后在 EvalPlus 0.3.1 沙箱为 **70.90%**）。论文分数仅作外部参考，现有本地结果不单独归因于隐状态对齐。完整表格、采样参数与限制见[评测成绩](docs/RESULTS.md)。

## 下载后运行 CPU 示例

安装 Python 3.11–3.13，推荐 3.12。首次安装 Python 依赖需要联网。以下命令在仓库根目录执行。

```sh
git clone --depth 1 https://github.com/XDE10/qwen-three-teacher-latent-mopd.git
cd qwen-three-teacher-latent-mopd
python scripts/quickstart.py --mode demo
```

下载 ZIP 后，在解压目录执行最后一条命令。启动器会按需创建 `.venv`，并在微型 Qwen2 上执行一次反向传播和 AdamW 更新。这一步无需下载模型权重或使用 GPU。

## 单卡 GPU 训练

使用 Linux 或 WSL2、单张支持 BF16 的 NVIDIA GPU 和 `curl`，并能访问固定版本的公开资源。历史 16K 正式训练使用单张 96 GB GPU。模型版本和显存说明见训练指南。

```sh
python scripts/quickstart.py --mode install-cuda --cuda-tag cu128
python scripts/quickstart.py --mode cuda-check
python scripts/quickstart.py --mode prepare
python scripts/quickstart.py --mode smoke
```

正式 62 步训练使用 `python scripts/quickstart.py --mode train`。直接执行 `python -m …` 或安装后的 `latent-mopd-*` 命令前，先激活虚拟环境或显式使用它的 Python。

- [训练、固定模型版本与学生推理](docs/latent_mopd_three.md)
- [断点恢复与派生续训](docs/latent_mopd_three_continuation.md)
- [开发集评测与 Docker 沙箱评分](docs/latent_mopd_three_final_evaluation.md)
- [完整评测成绩与适用范围](docs/RESULTS.md)

## 贡献与许可

参见[目录和执行入口](docs/README.md)、[贡献指南](.github/CONTRIBUTING.md)、[行为准则](.github/CODE_OF_CONDUCT.md)和[安全政策](.github/SECURITY.md)。本项目独立实现并致谢[原论文](https://arxiv.org/abs/2610.02381)，使用时请同时引用原论文与本仓库。项目代码采用 [MIT 许可证](LICENSE)；随仓评估夹具及按需下载的模型权重与公开数据集继续遵守各自上游许可证与使用条款。

---

<a name="english"></a>

# Qwen Three-Teacher Latent-MOPD

[简体中文](#简体中文) · **English**

[![MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A single-GPU implementation of the same-family last-three-layer recipe from [Latent-MOPD Table 1](https://arxiv.org/html/2610.02381v1#S4.T1). The student generates responses online. Each batch is routed to one frozen math, code, or logic teacher, which scores the same token sequence. Training combines Top-16 token advantages and last-three-layer hidden-state alignment. Inference loads only the 1.5B student.

## Results

- **Dev checkpoint selection.** After extending the 62-step run to 80 steps, Step 70 reached **87.50% (224/256)** on `math_dev` vs. **82.42% (211/256)** at Step 60 (exact two-sided McNemar $p=0.0410$, truncations reduced from 34 to 20); paired 128-item `code_dev` and `logic_dev` intervals spanned zero.
- **Historical Step 70 scores.** Original runs scored **50.42% on AIME24 (30×16)**, **36.88% on AIME25 (30×16)**, and **68.15% on BBH (1080×1)**; code suites were sensitive to reasoning output formatting and interface prompts (MBPP 378×2 rose from 16.40% under the original prompt to **70.90%** in the EvalPlus 0.3.1 sandbox with a reasoning-aware prompt and complete function extraction). Paper figures are external references, and local results do not isolate hidden-state supervision alone. See [Results](docs/RESULTS.md) for the full tables, sampling parameters, and scope limits.

## Run the CPU demo

Install Python 3.11–3.13 (3.12 recommended), then run from the repository root. The first setup needs internet access for Python packages.

```sh
git clone --depth 1 https://github.com/XDE10/qwen-three-teacher-latent-mopd.git
cd qwen-three-teacher-latent-mopd
python scripts/quickstart.py --mode demo
```

For a downloaded ZIP, unpack it and run the last command from the extracted root. The launcher creates `.venv` when needed and runs one backward pass and AdamW update on a tiny Qwen2 model. No model downloads or GPU are required for this demo.

## Train on a GPU

Use Linux or WSL2, one BF16-capable NVIDIA GPU, `curl`, and network access to the pinned public sources. The historical 16K run used a single 96 GB GPU. The training guide lists the model revisions and hardware considerations.

```sh
python scripts/quickstart.py --mode install-cuda --cuda-tag cu128
python scripts/quickstart.py --mode cuda-check
python scripts/quickstart.py --mode prepare
python scripts/quickstart.py --mode smoke
```

Use `python scripts/quickstart.py --mode train` for the 62-step recipe. Before running direct `python -m …` or installed `latent-mopd-*` commands, activate the virtual environment or invoke its interpreter explicitly.

- [Training, pinned models, and student inference](docs/latent_mopd_three.md)
- [Checkpoint recovery and derived continuation](docs/latent_mopd_three_continuation.md)
- [Dev evaluation and Docker-only code scoring](docs/latent_mopd_three_final_evaluation.md)
- [Full results and scope](docs/RESULTS.md)

## Contribute and license

See the [repository guide](docs/README.md), [contributing guide](.github/CONTRIBUTING.md), [code of conduct](.github/CODE_OF_CONDUCT.md), and [security policy](.github/SECURITY.md). This independent implementation credits the [original paper](https://arxiv.org/abs/2610.02381); please cite both the paper and this repository when using it. Repository code is under the [MIT License](LICENSE); bundled evaluation fixtures and externally downloaded model weights and public datasets remain under their respective upstream licenses and terms.
