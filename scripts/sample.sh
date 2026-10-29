#!/bin/bash
# Generate (or resume) response banks on one GPU with HF transformers.
#
# As a new job:   sbatch scripts/sample.sh <out_dir> [run_audit.py sample options...]
# Inside a held allocation (no new job):
#   srun --jobid=<jobid> --overlap -n1 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> \
#        bash scripts/sample.sh <out_dir> [options...]
#SBATCH -J rlvr-sample
#SBATCH -p gpu-a100
#SBATCH -A a100acct
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o /export/fs07/hzhan276/RL/logs/%x-%j.out
set -euo pipefail
OUT=${1:?usage: sample.sh <out_dir> [run_audit.py sample options...]}
shift
cd /export/fs07/hzhan276/RL
# The home filesystem is nearly full; keep checkpoint downloads on fs07.
export HF_HOME=${HF_HOME:-/export/fs07/hzhan276/hf_cache}
export PYTHONUNBUFFERED=1
PY=/home/hzhan276/miniconda3/envs/ted/bin/python
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} out=$OUT args=$*"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
$PY run_audit.py sample --config "${CONFIG:-configs/audit.json}" \
    --problems data/countdown-v1/problems.jsonl --out "$OUT" "$@"
$PY run_audit.py status --run "$OUT"
