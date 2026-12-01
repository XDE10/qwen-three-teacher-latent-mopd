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

def _discover_repo_root() -> Path:
    module_root = Path(__file__).resolve().parents[1]
    if (module_root / "pyproject.toml").is_file():
        return module_root
    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").is_file():
        return cwd
    return module_root


ROOT = _discover_repo_root()
DEFAULT_VENV = ROOT / ".venv"
DEFAULT_MANIFEST = ROOT / "runs" / "latent_mopd_three" / "release" / "manifest.json"
TORCH_VERSION = "2.8.0"
MIN_PYTHON = (3, 11)
MAX_PYTHON_EXCLUSIVE = (3, 14)
CORE_MODULES = ("torch", "transformers", "peft", "pytest", "math_verify")
PREPARE_BASE_MODULES = ("torch", "transformers", "peft", "math_verify")
PREPARE_DATA_MODULES = ("pyarrow", "reasoning_gym")
MODULE_TO_PACKAGE = {
    "math_verify": "math-verify[antlr4_13_2]==0.9.0",
    "pyarrow": "pyarrow==21.0.0",
    "reasoning_gym": "reasoning-gym==0.1.19",
}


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


def probe_python_version(python_exe: Path) -> tuple[int, int, int]:
    if python_exe.resolve() == Path(sys.executable).resolve():
        return (sys.version_info.major, sys.version_info.minor, sys.version_info.micro)
    res = subprocess.run(
        [str(python_exe), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if res.returncode != 0:
        raise SystemExit(f"Failed to query Python version for {python_exe}: {res.stderr.strip() or res.stdout.strip()}")
    parts = res.stdout.strip().split(".")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def check_python_version(python_exe: Path, *, label: str, venv_dir: Path | None = None) -> tuple[int, int, int]:
    version = probe_python_version(python_exe)
    if not (MIN_PYTHON <= version[:2] < MAX_PYTHON_EXCLUSIVE):
        ver_str = ".".join(str(x) for x in version)
        hint = (
            f"Remove or replace {venv_dir} using Python 3.11/3.12 (e.g. `rm -rf {venv_dir}`), "
            f"pass `--venv <new_path>`, or pass `--use-current-python`."
            if venv_dir is not None
            else "Run quickstart with a Python 3.11, 3.12, or 3.13 interpreter (3.12 recommended)."
        )
        raise SystemExit(
            f"Unsupported Python version {ver_str} for {label} ({python_exe}). "
            f"This project requires Python >=3.11,<3.14 (reasoning-gym==0.1.19 requires >=3.11). {hint}"
        )
    return version


def missing_modules(python_exe: Path, modules: tuple[str, ...]) -> list[str]:
    script = (
        "import importlib.util, json, sys; "
        "mods = sys.argv[1:]; "
        "print(json.dumps([m for m in mods if importlib.util.find_spec(m) is None]))"
    )
    res = subprocess.run(
        [str(python_exe), "-c", script, *modules],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if res.returncode != 0:
        return list(modules)
    import json
    return json.loads(res.stdout.strip() or "[]")


def has_core_deps(python_exe: Path) -> bool:
    return not missing_modules(python_exe, CORE_MODULES)


def check_prepare_deps(python_exe: Path) -> None:
    missing_base = missing_modules(python_exe, PREPARE_BASE_MODULES)
    missing_data = missing_modules(python_exe, PREPARE_DATA_MODULES)
    if not missing_base and not missing_data:
        return
    missing_all = missing_base + missing_data
    hints = []
    if "torch" in missing_base:
        hints.append(
            f'"{python_exe}" -m pip install torch=={TORCH_VERSION} '
            "--index-url https://download.pytorch.org/whl/cpu  "
            "(or use --index-url https://download.pytorch.org/whl/cu128 for CUDA)"
        )
    non_torch_base = [m for m in missing_base if m != "torch"]
    if non_torch_base:
        hints.append(f'"{python_exe}" -m pip install -r requirements/cpu.txt')
    if missing_data:
        pkgs = " ".join(MODULE_TO_PACKAGE.get(m, m) for m in missing_data)
        hints.append(f'"{python_exe}" -m pip install {pkgs}')
    raise SystemExit(
        f"Mode `prepare` is missing required packages in {python_exe}: {', '.join(missing_all)}.\n"
        f"Install them into that environment before running `--mode prepare`:\n  "
        + "\n  ".join(hints)
    )


def ensure_venv(venv_dir: Path) -> Path:
    py = venv_python(venv_dir)
    if not py.is_file():
        log(f"Creating virtual environment at {venv_dir} ...")
        run_cmd([sys.executable, "-m", "venv", str(venv_dir)])
    check_python_version(py, label="selected virtual environment", venv_dir=venv_dir)
    return py


def install_deps(python_exe: Path, device: str, cuda_tag: str, skip_torch: bool = False) -> None:
    run_cmd([str(python_exe), "-m", "pip", "install", "--upgrade", "pip"])
    if not skip_torch:
        wheel_tag = cuda_tag if device == "cuda" else "cpu"
        version = TORCH_VERSION
        # A bare version also matches an existing wheel with a different local tag.
        if device == "cuda" or sys.platform != "darwin":
            version += f"+{wheel_tag}"
        index_url = f"https://download.pytorch.org/whl/{wheel_tag}"
        run_cmd([str(python_exe), "-m", "pip", "install", f"torch=={version}", "--index-url", index_url])
    req = ROOT / "requirements" / ("cuda.txt" if device == "cuda" else "cpu.txt")
    run_cmd([str(python_exe), "-m", "pip", "install", "-r", str(req)])
    run_cmd([str(python_exe), "-m", "pip", "install", "--no-deps", "-e", "."])


def resolve_python(args: argparse.Namespace, device: str) -> Path:
    if args.use_current_python:
        py = Path(sys.executable)
        check_python_version(py, label="selected current interpreter")
        return py
    if args.mode in ("demo", "test", "verify") and has_core_deps(Path(sys.executable)) and not args.force_venv:
        log(f"Using current Python environment with core deps already installed: {sys.executable}")
        return Path(sys.executable)
    py = ensure_venv(args.venv)
    if args.mode in ("install-cpu", "install-cuda") or not has_core_deps(py):
        install_deps(py, device=device, cuda_tag=args.cuda_tag, skip_torch=args.skip_torch)
    return py


def resolve_manifest_path(manifest: Path) -> Path:
    return manifest if manifest.is_absolute() else (ROOT / manifest)


def prepare_auto_cmd(python_exe: Path, manifest: Path) -> list[str]:
    resolved = resolve_manifest_path(manifest).resolve()
    if resolved.name != "manifest.json":
        raise SystemExit(
            f"--mode prepare expects --manifest to end with 'manifest.json' (got {manifest}). "
            "Pass `--manifest <release_dir>/manifest.json` or call "
            "`python -m scripts.prepare_latent_mopd_three auto --output <release_dir>` directly."
        )
    release_dir = resolved.parent
    if release_dir == ROOT.resolve() or release_dir.parent == release_dir:
        raise SystemExit(
            f"--mode prepare cannot use repository or filesystem root as release directory ({manifest}). "
            "Pass a dedicated subdirectory such as `--manifest runs/my_release/manifest.json`."
        )
    if release_dir.exists() and not (release_dir / "manifest.json").is_file():
        raise SystemExit(
            f"Target release directory already exists without manifest.json: {release_dir}. "
            "Choose a fresh `--manifest` path or remove the incomplete directory before retrying."
        )
    cmd = [str(python_exe), "-m", "scripts.prepare_latent_mopd_three", "auto"]
    if resolved != DEFAULT_MANIFEST.resolve():
        candidate_dir = release_dir.with_name(release_dir.name + "_candidate")
        if candidate_dir.exists() and not (candidate_dir / "candidate_manifest.json").is_file():
            raise SystemExit(
                f"Associated candidate directory already exists without candidate_manifest.json: {candidate_dir}. "
                "Remove the incomplete candidate directory or choose a fresh `--manifest` path."
            )
        cmd.extend(["--candidate", str(candidate_dir), "--output", str(release_dir)])
    return cmd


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

    check_python_version(Path(sys.executable), label="launching interpreter")
    device = "cuda" if args.mode in ("install-cuda", "cuda-check", "smoke", "train") else "cpu"
    py = resolve_python(args, device=device)
    check_python_version(
        py,
        label="selected interpreter",
        venv_dir=None if py.resolve() == Path(sys.executable).resolve() else args.venv,
    )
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
        auto_cmd = prepare_auto_cmd(py, args.manifest)
        check_prepare_deps(py)
        run_cmd([str(py), "-m", "src.training.latent_mopd_three", "audit"])
        run_cmd([str(py), "-m", "scripts.restore_official_benchmarks"])
        run_cmd(auto_cmd)
        return 0

    if args.mode == "smoke":
        manifest = resolve_manifest_path(args.manifest)
        if not manifest.is_file():
            raise SystemExit(f"Release manifest not found: {manifest}. Run --mode prepare first.")
        run_cmd([
            str(py), "-m", "src.training.latent_mopd_three", "latent",
            "--manifest", str(manifest),
            "--output-root", str(ROOT / "runs" / "smoke"),
            "--steps", "6",
            "--prompts", "1",
            "--responses", "1",
            "--rollout-batch", "1",
            "--max-new-tokens", "1024",
        ])
        return 0

    if args.mode == "train":
        manifest = resolve_manifest_path(args.manifest)
        if not manifest.is_file():
            raise SystemExit(f"Release manifest not found: {manifest}. Run --mode prepare first.")
        run_cmd([
            str(py), "-m", "src.training.latent_mopd_three", "latent",
            "--manifest", str(manifest),
            "--output-root", str(args.output_root),
            "--steps", str(args.steps),
        ])
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
