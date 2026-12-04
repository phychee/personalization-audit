#!/usr/bin/env bash
# Separate Python environments for each upstream repo (their pins conflict).
# Run on each new pod, from the repo root, after runpod_setup.sh.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/root/.cache/uv   # off the volume: it refuses chmod, which uv needs to unpack wheels

# PLUS = an OpenRLHF fork: deepspeed 0.16.3, transformers 4.48.3, flash-attn 2.7.0.post2, ray 2.42.0.
# vLLM (for the 3B summaries) is not in its requirements.txt; vllm 0.7.2 matches torch 2.5.1.
uv venv third_party/plus/.venv --python 3.11
VIRTUAL_ENV=third_party/plus/.venv uv pip install torch==2.5.1 vllm==0.7.2 packaging ninja wheel "setuptools<70"
# Pins for what upstream leaves open. Without pyarrow<18 this resolves to pyarrow 26, which
# fails on import with the numpy<2 that vllm 0.7.2 needs.
VIRTUAL_ENV=third_party/plus/.venv uv pip install -r third_party/plus/requirements.txt --no-build-isolation \
  torch==2.5.1 vllm==0.7.2 "numpy<2" "pyarrow<18" datasets==3.2.0 peft==0.14.0 accelerate==1.3.0 \
  optimum==1.24.0 bitsandbytes==0.45.2 wandb==0.19.6 "setuptools<70"
VIRTUAL_ENV=third_party/plus/.venv uv pip install -e third_party/plus --no-deps

# VPL: README says python 3.10 (scipy 1.10.1 will not install on 3.12+).
# Its requirements.txt is mostly unpinned, and current transformers breaks its Trainer subclass.
# scikit-learn is imported by vae_utils.py but not listed upstream.
uv venv third_party/vpl/.venv --python 3.10
VIRTUAL_ENV=third_party/vpl/.venv uv pip install -r third_party/vpl/requirements.txt \
  torch==2.4.1 transformers==4.44.2 peft==0.12.0 accelerate==0.34.2 datasets==2.21.0 \
  "numpy<2" pandas==2.2.2 "pyarrow<18" scikit-learn==1.5.2 wandb==0.17.9 "setuptools<70"

third_party/plus/.venv/bin/python -c "import datasets, openrlhf.models, vllm, flash_attn; print('plus env ok')"
third_party/vpl/.venv/bin/python -c "import hidden_context" 2>/dev/null || \
  (cd third_party/vpl && .venv/bin/python -c "import hidden_context; print('vpl env ok')")
