#!/usr/bin/env python3
"""Cross-platform one-command quickstart & pipeline runner for Qwen Three-Teacher Latent-MOPD.

Examples:
  # One-command CPU demo (auto-creates .venv if needed and runs one real backward + AdamW step)
  python scripts/quickstart.py --mode demo

  # Use an existing Python environment (skip creating .venv)
  python scripts/quickstart.py --mode demo --use-current-python

  # Full CPU regression + repository integrity verification
  python scripts/quickstart.py --mode test --use-current-python

  # One-command GPU setup, data preparation, and 6-step smoke run
  python scripts/quickstart.py --mode install-cuda --cuda-tag cu128
  python scripts/quickstart.py --mode prepare
  python scripts/quickstart.py --mode smoke
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VENV = ROOT / ".venv"
DEFAULT_MANIFEST = ROOT / "runs" / "latent_mopd_three" / "release" / "manifest.json"
TORCH_VERSION = "2.8.0"


def log(msg: str) -> None:
    print(f"[quickstart] {msg}", flush=True)


def venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> None:
    log("$ " + " ".join(cmd))
    merged = os.environ.copy()
    if env:
        merged.update(env)
    subprocess.run(cmd, cwd=ROOT, env=merged, check=True)


def has_core_deps(python_exe: Path) -> bool:
    code = "import torch, transformers, peft, pytest, math_verify"
    res = subprocess.run(
        [str(python_exe), "-c", code],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return res.returncode == 0


def ensure_venv(venv_dir: Path) -> Path:
    py = venv_python(venv_dir)
    if not py.is_file():
        log(f"Creating virtual environment at {venv_dir} ...")
        run_cmd([sys.executable, "-m", "venv", str(venv_dir)])
    return py


def install_deps(python_exe: Path, device: str, cuda_tag: str, skip_torch: bool = False) -> None:
    run_cmd([str(python_exe), "-m", "pip", "install", "--upgrade", "pip"])
    if not skip_torch:
        index_url = (
            f"https://download.pytorch.org/whl/{cuda_tag}"
            if device == "cuda"
            else "https://download.pytorch.org/whl/cpu"
        )
        run_cmd([str(python_exe), "-m", "pip", "install", f"torch=={TORCH_VERSION}", "--index-url", index_url])
    req = ROOT / "requirements" / ("cuda.txt" if device == "cuda" else "cpu.txt")
    run_cmd([str(python_exe), "-m", "pip", "install", "-r", str(req)])
    run_cmd([str(python_exe), "-m", "pip", "install", "--no-deps", "-e", "."])


def resolve_python(args: argparse.Namespace, device: str) -> Path:
    if args.use_current_python:
        return Path(sys.executable)
    if args.mode in ("demo", "test", "verify") and has_core_deps(Path(sys.executable)) and not args.force_venv:
        log(f"Using current Python environment with core deps already installed: {sys.executable}")
        return Path(sys.executable)
    py = ensure_venv(args.venv)
    if args.mode in ("install-cpu", "install-cuda") or not has_core_deps(py):
        install_deps(py, device=device, cuda_tag=args.cuda_tag, skip_torch=args.skip_torch)
    return py


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One-command setup, verification, and training launcher.")
    parser.add_argument(
        "--mode",
        choices=(
            "demo",
            "test",
            "verify",
            "install-cpu",
            "install-cuda",
            "cuda-check",
            "audit",
            "prepare",
            "smoke",
            "train",
        ),
        default="demo",
        help="Action to execute (default: demo)",
    )
    parser.add_argument("--venv", type=Path, default=DEFAULT_VENV, help="Virtualenv path (default: .venv)")
    parser.add_argument("--use-current-python", action="store_true", help="Run with the current Python interpreter")
    parser.add_argument("--force-venv", action="store_true", help="Always use/create --venv instead of current Python")
    parser.add_argument("--cuda-tag", default="cu128", help="PyTorch CUDA wheel tag (default: cu128)")
    parser.add_argument("--skip-torch", action="store_true", help="Skip installing torch (keep existing torch)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Approved release manifest path")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / "formal", help="Training output root")
    parser.add_argument("--steps", type=int, default=62, help="Training steps for --mode train (default: 62)")
    args = parser.parse_args(argv)

    device = "cuda" if args.mode in ("install-cuda", "cuda-check", "smoke", "train") else "cpu"
    py = resolve_python(args, device=device)
    omp_env = {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2")}

    if args.mode in ("install-cpu", "install-cuda"):
        log(f"Environment ready at {py}")
        return 0

    if args.mode == "verify":
        run_cmd([str(py), "tools/verify_repository.py"])
        run_cmd([str(py), "-m", "compileall", "-q", "src", "scripts", "tests", "tools"])
        log("Repository verification passed.")
        return 0

    if args.mode == "demo":
        run_cmd([str(py), "tools/verify_repository.py"])
        run_cmd([str(py), "-m", "pytest", "-q", "tests/test_latent_mopd_three.py", "-k", "one_update"], env=omp_env)
        log("CPU quickstart demo succeeded (one real backward + AdamW update verified).")
        return 0

    if args.mode == "test":
        run_cmd([str(py), "tools/verify_repository.py"])
        run_cmd([str(py), "-m", "compileall", "-q", "src", "scripts", "tests", "tools"])
        run_cmd([str(py), "-m", "pytest", "-q"], env=omp_env)
        log("Full CPU regression suite passed.")
        return 0

    if args.mode == "cuda-check":
        check = (
            "import torch; "
            "assert torch.cuda.is_available(), 'CUDA is not available'; "
            "assert torch.cuda.is_bf16_supported(), 'BF16 is not supported on this GPU'; "
            "print('CUDA devices:', torch.cuda.device_count(), '| GPU 0:', torch.cuda.get_device_name(0))"
        )
        run_cmd([str(py), "-c", check])
        return 0

    if args.mode == "audit":
        run_cmd([str(py), "-m", "src.training.latent_mopd_three", "audit"])
        return 0

    if args.mode == "prepare":
        run_cmd([str(py), "-m", "src.training.latent_mopd_three", "audit"])
        run_cmd([str(py), "-m", "scripts.restore_official_benchmarks"])
        run_cmd([str(py), "-m", "scripts.prepare_latent_mopd_three", "auto"])
        return 0

    if args.mode == "smoke":
        if not args.manifest.is_file():
            raise SystemExit(f"Release manifest not found: {args.manifest}. Run --mode prepare first.")
        run_cmd([
            str(py), "-m", "src.training.latent_mopd_three", "latent",
            "--manifest", str(args.manifest),
            "--output-root", str(ROOT / "runs" / "smoke"),
            "--steps", "6",
            "--prompts", "1",
            "--responses", "1",
            "--rollout-batch", "1",
            "--max-new-tokens", "1024",
        ])
        return 0

    if args.mode == "train":
        if not args.manifest.is_file():
            raise SystemExit(f"Release manifest not found: {args.manifest}. Run --mode prepare first.")
        run_cmd([
            str(py), "-m", "src.training.latent_mopd_three", "latent",
            "--manifest", str(args.manifest),
            "--output-root", str(args.output_root),
            "--steps", str(args.steps),
        ])
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
