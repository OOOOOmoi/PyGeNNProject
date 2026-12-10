#!/bin/bash
# Wang-Buzsaki 1996 ING 模型 GeNN+MPI (MAM_MPI) 版运行脚本
# 用法: ./run_mpi.sh [wb1996_mpi.py 的参数...]
#   ./run_mpi.sh                          # 默认 Msyn=100, 2 workers, GPU 0+1
#   ./run_mpi.sh --Msyn 60                # 稀疏连接 (论文 Fig.8 条件)
#   ./run_mpi.sh --Msyn 30 --tag desync
#   ./run_mpi.sh --batch-steps 1 --tag b1 # 每步更新耦合 (框架近似下限对照)

# CUDA 环境 (.bashrc 中的 export 行有粘连错误, 非交互 shell 不生效, 故在此显式设置)
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CUDA_PATH/lib64

PY=~/miniconda3/envs/pygenn52/bin/python
cd "$(dirname "$0")"
mkdir -p GenCODE output log
exec $PY wb1996_mpi.py "$@"
