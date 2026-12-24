#!/usr/bin/env bash
# Run this same command on every node allocated by the job scheduler.
set -euo pipefail
target_gpus="${1:?usage: launch_robocoliseum2_job.sh 64}"
if [[ "$target_gpus" != 64 ]]; then
  echo 'This launcher requires the 64-GPU training configuration' >&2
  exit 2
fi
: "${RUN_DIR:?Set a unique shared RUN_DIR; use the same directory only for explicit resume}"
: "${MASTER_ADDR:?Set the first allocated node address}"
: "${NODE_RANK:?Set the job node rank, starting at zero}"
export MASTER_PORT="${MASTER_PORT:-29521}"
node_gpus="${NPROC_PER_NODE:-8}"
if [[ ! "$node_gpus" =~ ^[1-9][0-9]*$ || ! "$NODE_RANK" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo 'NPROC_PER_NODE must be positive; NODE_RANK must be a nonnegative integer' >&2; exit 2
fi
nodes="${NNODES:-$((target_gpus / node_gpus))}"
if [[ ! "$nodes" =~ ^[1-9][0-9]*$ ]]; then
  echo 'NNODES must be a positive integer' >&2; exit 2
fi
if (( nodes * node_gpus != target_gpus )); then
  echo 'NNODES * NPROC_PER_NODE must equal the selected GPU count' >&2; exit 2
fi
if (( NODE_RANK < 0 || NODE_RANK >= nodes )); then
  echo 'NODE_RANK is outside the allocated job topology' >&2; exit 2
fi
xr0_python="${XR0_PYTHON:-python3}"
source_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$source_root"
export PYTHONPATH="$source_root/xr0${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MAX_JOBS="${MAX_JOBS:-4}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${TMPDIR:-/tmp}/xr0_torch_extensions/${HOSTNAME:-node}}"
visible_gpus="$("$xr0_python" -c 'import torch; print(torch.cuda.device_count())')"
if (( visible_gpus != node_gpus )); then
  echo 'Visible GPUs do not match NPROC_PER_NODE; check job GPU allocation' >&2; exit 2
fi
args=(--config "xr0/configs/robocoliseum2/h100_64gpu_8epoch.json" --output "$RUN_DIR")
if [[ -n "${RESUME_TAG:-}" ]]; then args+=(--resume "$RESUME_TAG"); fi
if [[ -n "${SHORT_UPDATES:-}" ]]; then args+=(--stop-after-updates "$SHORT_UPDATES"); fi
exec "$xr0_python" -m torch.distributed.run --nnodes "$nodes" --nproc-per-node "$node_gpus" \
  --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" --max-restarts 0 \
  xr0/tools/train_robocoliseum2.py "${args[@]}"
