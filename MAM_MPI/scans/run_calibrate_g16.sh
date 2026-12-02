#!/bin/bash
# 在 ccfix 结构、g=-16 上重做 V1 逐群体 external 标定
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1

exec python scans/calibrate_ext.py --g -16 --iters 8 --duration 2000 --burn 0.5 --group \
    --data model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json \
    --tag ccfix --init output/ext_cal/init_g16.json
