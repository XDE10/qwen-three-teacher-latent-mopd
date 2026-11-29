# Contributing

Thank you for your interest in contributing to **Qwen Three-Teacher Latent-MOPD**!

## Development Setup

```bash
python scripts/quickstart.py --mode demo
```

Or manually install into a Python 3.11–3.13 virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/cpu.txt
python -m pip install --no-deps -e .
```

## Required Checks Before Opening a PR

1. Run the full CPU test suite:
   ```bash
   OMP_NUM_THREADS=2 python -m pytest -q
   ```
2. Run repository integrity & anti-hardcoding verification:
   ```bash
   python tools/verify_repository.py
   ```
3. Run syntax verification:
   ```bash
   python -m compileall -q src scripts tests tools
   ```

## Core Invariants to Preserve

- **Single-template token routing**: Prompts are tokenized once with the student tokenizer and passed verbatim (`input_ids`, `attention_mask`) to frozen teachers. Never re-decode or apply teacher chat templates.
- **Contiguous common vocabulary**: Token log-probabilities are always normalized over the audited 151,665 contiguous IDs (`0..151664`).
- **Sandboxed code execution**: Model-generated code must only execute inside Docker containers, never directly on the host machine.
- **No personal hardcoding**: Do not commit machine-specific paths, cloud drive aliases, credentials, or large artifacts/weights.
