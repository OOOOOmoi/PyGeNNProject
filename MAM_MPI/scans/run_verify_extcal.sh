#!/bin/bash
# 10 s 复核：使用标定后的 ext_cal.json（g=-20）
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1

python CustomModel_MPI.py --duration 10000 --AreaNum 1 --save-spike \
    --gpu-ids 0 --compile-slot 0 --g -20 --ext-scale 0.02 \
    --data-json model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json \
    --ext-json output/ext_cal/ext_cal.json
echo "EXIT=$?"
