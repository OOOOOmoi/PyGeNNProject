#!/bin/bash
# =============================================================================
# 方案 B：修正量纲下扫 wi（w 固定 1.0）
#   wi = 0.05, 0.10, ..., 0.50   （10 组，步长 0.05）
#   8 区探针 V1,V2,VP,V3,V3A,MT,V4t,V4；1.5 s；g=-16；cc-gain=1
#   4 条 lane（GPU 6-9），各自串行
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log/planB

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"
W=1.0
WIS=("0.05" "0.10" "0.15" "0.20" "0.25" "0.30" "0.35" "0.40" "0.45" "0.50")
GPUS=(6 7 8 9)

run_one() {
    local wi=$1 gpu=$2
    local tag="cgb_wi${wi}"
    python CustomModel_MPI.py --duration 1500 --AreaNum 8 --save-spike \
        --gpu-ids "$gpu" --compile-slot 0 --g -16 --ext-scale 0.02 \
        --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
        --tag "$tag" --w-cc "$W" --w-cc-i "$wi" --cc-gain 1.0 \
        > "log/planB/${tag}.log" 2>&1
    echo "$tag gpu=$gpu rc=$? $(date +%H:%M:%S)" >> log/planB/progress.txt
}

for lane in 0 1 2 3; do
    (
        gpu=${GPUS[$lane]}
        for ((i=lane; i<${#WIS[@]}; i+=4)); do
            run_one "${WIS[$i]}" "$gpu"
        done
    ) &
done
wait
echo "[$(date +%H:%M:%S)] ALL DONE $(wc -l < log/planB/progress.txt 2>/dev/null) 组"
