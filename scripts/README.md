# Script Entry Points

Run scripts from the repository root via `python -m scripts.<module> --help` (or via installed CLI commands from `pyproject.toml`).

- [`scripts/quickstart.py`](quickstart.py): Cross-platform one-command setup, CPU demo, test runner, data prep, and GPU launcher.
- [`scripts/prepare_latent_mopd_three.py`](prepare_latent_mopd_three.py): Download pinned public sources, deduplicate against protected sets, and build the approved three-domain training release (`build`, `approve`, `auto`).
- [`scripts/restore_official_benchmarks.py`](restore_official_benchmarks.py): Download and SHA-256 verify official EvalPlus benchmark JSONLs.
- [`scripts/evaluate_latent_mopd_three_dev.py`](evaluate_latent_mopd_three_dev.py): Generate and score three-domain development sets.
- [`scripts/score_code_local_v3.py`](score_code_local_v3.py): Docker-sandboxed local code scorer for `code_dev`, `humanevalplus`, and `mbppplus`.
- [`scripts/evaluate_code_v2.py`](evaluate_code_v2.py) & [`scripts/evaluate_evalplus_v2.py`](evaluate_evalplus_v2.py): Underlying Docker evaluation drivers and worker scripts (`code_eval_worker_v2.py`, `code_eval_worker_v3.py`, `code_sandbox_worker.py`).
- [`scripts/continue_latent_mopd_three.py`](continue_latent_mopd_three.py): Derived checkpoint continuation (`checkpoint-N` -> extended budget) preserving optimizer and RNG states.
- [`scripts/docker/evalplus-0.3.1.Dockerfile`](docker/evalplus-0.3.1.Dockerfile): Reproducible Docker image definition for EvalPlus v0.3.1 scoring.
