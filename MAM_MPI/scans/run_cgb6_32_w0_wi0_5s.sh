#!/bin/bash
# 32 区、5 s、w=0 / wi=0（切断跨区连接）、g=-16、cc-gain=1、当前 ext 表
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log/cgb6

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"

python CustomModel_MPI.py --duration 5000 --AreaNum 32 --save-spike \
    --gpu-ids 0 1 2 3 4 5 6 7 8 9 --compile-slot 0 --g -16 --ext-scale 0.02 \
    --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
    --tag cgb6 --w-cc 0 --w-cc-i 0 --cc-gain 1.0 \
    > log/cgb6/w0_wi0_5s.log 2>&1
echo "cgb6 5s w=0 wi=0 rc=$? $(date +%H:%M:%S)" >> log/cgb6/progress.txt
echo "[$(date +%H:%M:%S)] DONE"
