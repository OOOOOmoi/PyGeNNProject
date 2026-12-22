#!/bin/bash
# 8 区探针、10 s、w=0.11 / wi=0.04、g=-16、cc-gain=1、当前 ext 表
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log/cgb7

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"

python CustomModel_MPI.py --duration 10000 --AreaNum 8 --save-spike \
    --gpu-ids 1 2 3 4 --compile-slot 0 --g -16 --ext-scale 0.02 \
    --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
    --tag cgb7 --w-cc 0.11 --w-cc-i 0.04 --cc-gain 1.0 \
    > log/cgb7/w0.11_wi0.04_10s.log 2>&1
echo "cgb7 10s w=0.11 wi=0.04 rc=$? $(date +%H:%M:%S)" >> log/cgb7/progress.txt
echo "[$(date +%H:%M:%S)] DONE"
