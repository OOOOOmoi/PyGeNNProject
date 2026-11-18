#!/bin/bash
# HMAM_MPI_360 — 360 脑区 (HCP-MMP) 小规模烟雾测试
# 默认: 4 个互连的右半球视觉区 (MT/MST/V6A/V3B), 每区 1 worker × 1 GPU, 500ms
# 用法: bash runner_360.sh [额外参数会透传给 HMAM_MPI_360.py]

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52

# CUDA env vars 必须显式 export, 因为 conda env vars 不会通过 Process() 继承给子进程
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=/home/yangjinhao/CUDA/cuda-12.0/bin:$PATH
export LD_LIBRARY_PATH=/home/yangjinhao/CUDA/cuda-12.0/lib64:${LD_LIBRARY_PATH:-}

cd "$(dirname "$0")"

ARGS="--duration 500"
ARGS="$ARGS --areas R_023_MT,R_002_MST,R_152_V6A,R_019_V3B"
ARGS="$ARGS --gpus 0,1,2,3"
ARGS="$ARGS --rate-scale 5"

mkdir -p log
RUN_LOG="log/run_360_$(date +%Y%m%d_%H%M%S).out"
nohup python HMAM_MPI_360.py $ARGS "$@" > "$RUN_LOG" 2>&1 &
echo "PID=$!"
echo "LOG=$RUN_LOG"
