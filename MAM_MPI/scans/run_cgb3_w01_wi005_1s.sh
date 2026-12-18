#!/bin/bash
# 1 s, 8 区探针, w=0.1 / wi=0.05, g=-16, cc-gain=1, 当前 ext 表
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log/cgb3

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"

python CustomModel_MPI.py --duration 1000 --AreaNum 8 --save-spike \
    --gpu-ids 6 --compile-slot 0 --g -16 --ext-scale 0.02 \
    --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
    --tag cgb3 --w-cc 0.1 --w-cc-i 0.05 --cc-gain 1.0 \
    > log/cgb3/w0.1_wi0.05_1s.log 2>&1
echo "cgb3 w=0.1 wi=0.05 1s gpu=6 rc=$? $(date +%H:%M:%S)" >> log/cgb3/progress.txt
echo "[$(date +%H:%M:%S)] DONE"
