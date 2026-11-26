#!/bin/bash
# 启动逐群体 external 标定（默认 g=-20，2 s 短仿真迭代，分组模式）
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1

G=${1:--20}
ITERS=${2:-12}
INIT=${3:-output/ext_cal/init_g20.json}

exec python scans/calibrate_ext.py --g "$G" --iters "$ITERS" \
    --duration 2000 --burn 0.5 --init "$INIT" --group
