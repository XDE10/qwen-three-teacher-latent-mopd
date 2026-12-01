# 贡献指南

使用 Python 3.11–3.13，在仓库根目录运行以下命令。

```sh
python scripts/quickstart.py --mode test
```

该命令会运行仓库完整性校验、语法编译检查与 CPU 回归测试。提交普通问题时，请附上运行命令、提交版本、环境信息和简短结果；提交 PR 时请说明用户可见改动及所跑验证。

请保持学生分词协议、151,665 连续共同词表、训练与评测隔离，以及模型生成代码仅在 Docker 沙箱内执行的约束。提交中请排除凭据、机器专属配置、模型权重和临时结果。安全问题请按[安全政策](SECURITY.md)私下报告。

---

# Contributing

Run from the repository root with Python 3.11–3.13.

```sh
python scripts/quickstart.py --mode test
```

This command runs repository verification, syntax checks, and the CPU regression suite. Include the command, commit, environment, and a concise result when reporting ordinary bugs. For a pull request, describe the user-facing change and include the checks you ran.

Preserve the student tokenization contract, the 151,665-token common vocabulary, the training and evaluation split, and Docker-only execution of model-generated code. Keep credentials, machine-specific configuration, checkpoints, and temporary results out of commits. Report security concerns through the [security policy](SECURITY.md).
