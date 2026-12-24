#!/usr/bin/env bash
# Source this file in bash on the tested image.
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [[ -x /usr/local/python3.11.14/bin/python ]]; then
  export PATH=/usr/local/python3.11.14/bin:$PATH
fi
export OMP_NUM_THREADS=4
export MODEL_DIR="${MODEL_DIR:-/model/Qwen3-0.6B}"
export HF_HUB_OFFLINE=1
