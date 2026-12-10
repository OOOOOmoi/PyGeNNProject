#!/bin/bash
# =============================================================================
# 方案 A：修正量纲下扫 w（wi 固定 0.8），含 w=0 对照
#   w = 0, 0.05, 0.10, ..., 0.50   （11 组）
#   8 区探针 V1,V2,VP,V3,V3A,MT,V4t,V4；1.5 s；g=-16；cc-gain=1
#   4 条 lane（GPU 1-4），各自串行
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log/planA

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"
WI=0.8
COMBOS=("0.00" "0.05" "0.10" "0.15" "0.20" "0.25" "0.30" "0.35" "0.40" "0.45" "0.50")
GPUS=(1 2 3 4)

run_one() {
    local w=$1 gpu=$2
    local tag="cga_w${w}"
    python CustomModel_MPI.py --duration 1500 --AreaNum 8 --save-spike \
        --gpu-ids "$gpu" --compile-slot 0 --g -16 --ext-scale 0.02 \
        --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
        --tag "$tag" --w-cc "$w" --w-cc-i "$WI" --cc-gain 1.0 \
        > "log/planA/${tag}.log" 2>&1
    echo "$tag gpu=$gpu rc=$? $(date +%H:%M:%S)" >> log/planA/progress.txt
}

for lane in 0 1 2 3; do
    (
        gpu=${GPUS[$lane]}
        for ((i=lane; i<${#COMBOS[@]}; i+=4)); do
            run_one "${COMBOS[$i]}" "$gpu"
        done
    ) &
done
wait
echo "[$(date +%H:%M:%S)] ALL DONE $(wc -l < log/planA/progress.txt 2>/dev/null) 组"
