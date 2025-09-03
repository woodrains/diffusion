#!/bin/bash
set -euo pipefail

# 确保在 rtl_pilot
if [[ "${CONDA_DEFAULT_ENV:-}" != "rtl_pilot" ]]; then
  echo "请先激活 conda 环境: rtl_pilot (当前: ${CONDA_DEFAULT_ENV:-none})"
  exit 1
fi

PYTHON=${PYTHON:-python}

# 入口脚本（后续实现）
${PYTHON} -u train/train_eyeriss_dp.py "$@" | cat 