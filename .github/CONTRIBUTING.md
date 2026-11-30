# Contributing

Run from the repository root with Python 3.11–3.13.

```sh
python scripts/quickstart.py --mode test
```

This command runs the CPU regression suite, repository verification, and a syntax check. Include the command, commit, environment, and a concise result when reporting ordinary bugs. For a pull request, describe the user-facing change and include the checks you ran.

Preserve the student tokenization contract, the audited common vocabulary, the training and evaluation split, and Docker-only execution of model-generated code. Keep credentials, machine-specific configuration, checkpoints, and temporary results out of commits. Report security concerns through the [security policy](SECURITY.md).

# 贡献指南

使用 Python 3.11–3.13，在仓库根目录运行上面的命令。提交普通问题时，请附运行命令、提交版本、环境和简短结果。提交 PR 时说明用户可见改动和验证情况。

请保留学生分词协议、共同词表、训练与评测隔离，以及 Docker 沙箱执行约束。提交中请排除凭据、机器专属配置、权重和临时结果。安全问题请按[安全政策](SECURITY.md)私下提交。
