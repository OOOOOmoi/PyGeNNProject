#!/bin/bash
# Wang 1999 持续放电模型 PyGeNN 复现运行脚本
# 用法: ./run.sh [--cond fig2|fig4|fig5_ampa|fig5_nmda|fig8_tau80|fig8_tau18|fig8_tau17] [其他参数]
#   ./run.sh                    # 默认 fig2
#   ./run.sh --cond fig4
#   ./run.sh --cond fig8_tau17 --gpu 1

# CUDA 环境 (.bashrc 中的 export 行有粘连错误, 非交互 shell 不生效, 故在此显式设置)
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CUDA_PATH/lib64

# 仅用 GPU 0/1 (其余被占用), 默认 GPU 0
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

PY=~/miniconda3/envs/pygenn52/bin/python
cd "$(dirname "$0")"
mkdir -p output
exec $PY wang1999_pygenn.py "$@"
