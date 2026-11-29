PYTHON ?= python
CUDA_TAG ?= cu128
MANIFEST ?= runs/latent_mopd_three/release/manifest.json
OUTPUT_ROOT ?= runs/formal
STEPS ?= 62

.PHONY: help demo test verify install-cpu install-cuda cuda-check audit prepare smoke train clean

help:
	@echo "Qwen Three-Teacher Latent-MOPD — Common Commands:"
	@echo "  make demo          One-command CPU quickstart (verify + 1 real backward/AdamW step)"
	@echo "  make test          Run full CPU test suite + repository integrity checks"
	@echo "  make verify        Verify repository files, digests, and zero hardcoding"
	@echo "  make install-cpu   Create .venv and install CPU dependencies"
	@echo "  make install-cuda  Create .venv and install CUDA dependencies (CUDA_TAG=$(CUDA_TAG))"
	@echo "  make cuda-check    Verify single-GPU BF16 CUDA readiness"
	@echo "  make audit         Download & audit 4 pinned tokenizers (151,665 shared support)"
	@echo "  make prepare       One-command pinned dataset download, dedup, and release build"
	@echo "  make smoke         Run 6-step GPU smoke test"
	@echo "  make train         Run full $(STEPS)-step three-teacher Latent-MOPD training"
	@echo "  make clean         Remove Python build/test caches (preserves runs/)"

demo:
	$(PYTHON) scripts/quickstart.py --mode demo

test:
	$(PYTHON) scripts/quickstart.py --mode test

verify:
	$(PYTHON) scripts/quickstart.py --mode verify --use-current-python

install-cpu:
	$(PYTHON) scripts/quickstart.py --mode install-cpu

install-cuda:
	$(PYTHON) scripts/quickstart.py --mode install-cuda --cuda-tag $(CUDA_TAG)

cuda-check:
	$(PYTHON) scripts/quickstart.py --mode cuda-check

audit:
	$(PYTHON) scripts/quickstart.py --mode audit

prepare:
	$(PYTHON) scripts/quickstart.py --mode prepare --manifest "$(MANIFEST)"

smoke:
	$(PYTHON) scripts/quickstart.py --mode smoke --manifest "$(MANIFEST)"

train:
	$(PYTHON) scripts/quickstart.py --mode train --manifest "$(MANIFEST)" --output-root "$(OUTPUT_ROOT)" --steps $(STEPS)

clean:
	rm -rf .pytest_cache build dist *.egg-info
	find src scripts tests tools -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
