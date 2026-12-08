#!/bin/bash
# =============================================================================
# wi 扫描（多区探针）
#   探针区: AreaNum=8 -> V1, V2, VP, V3, V3A, MT, V4t, V4
#   wi: 0 -> 0.8，步长 0.05（17 个点，含端点）
#   w : 1.9（当前配置）, 5, 10
#   共 51 组；8 条 lane，每条 lane 独占 1 张卡串行跑自己的子集
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log/wiscan

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"
DUR=1500

# 生成 51 组组合（顺序固定，便于按 lane 分派）
COMBOS=()
for W in 1.9 5 10; do
    for i in $(seq 0 16); do
        WI=$(awk -v i=$i 'BEGIN{printf "%.2f", i*0.05}')
        COMBOS+=("${W}:${WI}")
    done
done
echo "组合数: ${#COMBOS[@]}"

run_one() {
    local idx=$1 lane=$2
    local spec=${COMBOS[$idx]}
    local W=${spec%%:*} WI=${spec##*:}
    local tag="s_w${W}_wi${WI}"
    python CustomModel_MPI.py --duration $DUR --AreaNum 8 --save-spike \
        --gpu-ids "$lane" --compile-slot 0 --g -16 --ext-scale 0.02 \
        --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
        --tag "$tag" --w-cc "$W" --w-cc-i "$WI" \
        > "log/wiscan/${tag}.log" 2>&1
    echo "$idx $W $WI $lane rc=$? $(date +%H:%M:%S)" >> log/wiscan/progress.txt
}

export -f run_one 2>/dev/null || true

# 8 条 lane
for lane in 0 1 2 3 4 5 6 7; do
    (
        for ((i=lane; i<${#COMBOS[@]}; i+=8)); do
            run_one "$i" "$lane"
        done
    ) &
done

wait
echo "[$(date +%H:%M:%S)] ALL DONE  $(wc -l < log/wiscan/progress.txt) 组"
