#!/bin/bash
# =============================================================================
# 方案 C：基线 (w=0.1, wi=0.05) 附近的细粒度二维网格
#   w  = 0.00 .. 0.12  步长 0.01  (13 点)
#   wi = 0.00 .. 0.08  步长 0.01  (9 点)
#   共 117 组；8 区探针、1.5 s、g=-16、cc-gain=1、当前 ext 表
#   10 条 lane（GPU 0-9），动态领取任务
#   输出: output/spike/spike_1.5s_AreaNum8_ext0.02_balancedjson_cgb4_w{w}_wi{wi}_extcal_GPU1
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log/planC

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"
GPUS=(0 1 2 3 4 5 6 7 8 9)
NL=${#GPUS[@]}

TASKS=()
for w in 0 0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.10 0.11 0.12; do
    for wi in 0 0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08; do
        TASKS+=("$w $wi")
    done
done
echo "[$(date +%H:%M:%S)] total tasks ${#TASKS[@]}"

run_one() {
    local w=$1 wi=$2 gpu=$3
    local logf="log/planC/cgb4_w${w}_wi${wi}.log"
    python CustomModel_MPI.py --duration 1500 --AreaNum 8 --save-spike \
        --gpu-ids "$gpu" --compile-slot 0 --g -16 --ext-scale 0.02 \
        --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
        --tag cgb4 --w-cc "$w" --w-cc-i "$wi" --cc-gain 1.0 \
        > "$logf" 2>&1
    echo "w=$w wi=$wi gpu=$gpu rc=$? $(date +%H:%M:%S)" >> log/planC/progress.txt
}

for ((lane=0; lane<NL; lane++)); do
    (
        gpu=${GPUS[$lane]}
        for ((i=lane; i<${#TASKS[@]}; i+=NL)); do
            read -r w wi <<< "${TASKS[$i]}"
            run_one "$w" "$wi" "$gpu"
        done
    ) &
done
wait
echo "[$(date +%H:%M:%S)] ALL DONE $(wc -l < log/planC/progress.txt 2>/dev/null) 组"
