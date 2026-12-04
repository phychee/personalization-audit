#!/usr/bin/env bash
# Per-pod setup on RunPod. Run once on each new pod, after cloning (README, "Running Pets and UF-P2").
#
# RunPod network volumes refuse chmod, which git, uv and HF datasets need. So the code and
# Python envs live on the pod disk (/root, lost with the pod), and only what must survive
# lives on the volume: data/, outputs/, logs/ (symlinked into the repo). Caches (uv, HF models)
# stay on the pod disk too: the template points them at /workspace/.cache, where downloads broke.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=$(pwd)
for d in data outputs logs; do
  mkdir -p "/workspace/$d"
  [ -e "$d" ] || ln -s "/workspace/$d" "$d"
done
command -v uv >/dev/null || pip install uv || pip install --break-system-packages uv
export XDG_CACHE_HOME=/root/.cache HF_HOME=/root/.cache/huggingface UV_CACHE_DIR=/root/.cache/uv
uv sync --frozen --extra dev        # exact versions from uv.lock
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux)

# Every new shell and tmux pane starts in the repo with the venv and pod settings. The settings
# file is rewritten on every run, so a rerun after `git pull` updates them; ~/.bashrc only sources it.
cat > ~/.zaudit_env <<EOF
cd $repo && source .venv/bin/activate
[ -f .env ] && { set -a; source <(tr -d '\r' < .env); set +a; }   # tolerate Windows line endings
export ZAUDIT_SCRATCH=/root/scratch      # upstream scratch off the volume (see Run.scratch)
export XDG_CACHE_HOME=/root/.cache HF_HOME=/root/.cache/huggingface UV_CACHE_DIR=/root/.cache/uv   # off the volume
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE   # these would beat HF_HOME
unset HF_HUB_ENABLE_HF_TRANSFER          # the template sets it, but hf_transfer is not installed
EOF
grep -q "zaudit_env" ~/.bashrc || echo 'source ~/.zaudit_env   # z-audit pod' >> ~/.bashrc
[ -f .env ] || echo ">>> set WANDB_API_KEY and HF_TOKEN: RunPod Secrets, or a .env file in the repo root"
echo "setup done. next: exec bash, then bash infra/setup_upstream_envs.sh"
