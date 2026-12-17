#!/bin/bash
# =============================================================================
# 方案 B2：修正量纲下二维扫描 w x wi
#   w  = 0.1, 0.2, 0.3, 0.5
#   wi = 0.05, 0.10, 0.15, 0.25        （共 16 组）
#   8 区探针 V1,V2,VP,V3,V3A,MT,V4t,V4；1.5 s；g=-16；cc-gain=1
#   4 条 lane（GPU 6-9），每条 lane 负责一个 w 的完整 wi 行
#   输出目录: output/spike/spike_1.5s_AreaNum8_ext0.02_balancedjson_cgb2_w{w}_wi{wi}_extcal_GPU1
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log/planB2

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"
WS=("0.1" "0.2" "0.3" "0.5")
WIS=("0.05" "0.10" "0.15" "0.25")
GPUS=(6 7 8 9)

run_one() {
    local w=$1 wi=$2 gpu=$3
    local logf="log/planB2/cgb2_w${w}_wi${wi}.log"
    python CustomModel_MPI.py --duration 1500 --AreaNum 8 --save-spike \
        --gpu-ids "$gpu" --compile-slot 0 --g -16 --ext-scale 0.02 \
        --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
        --tag cgb2 --w-cc "$w" --w-cc-i "$wi" --cc-gain 1.0 \
        > "$logf" 2>&1
    echo "cgb2 w=$w wi=$wi gpu=$gpu rc=$? $(date +%H:%M:%S)" >> log/planB2/progress.txt
}

for lane in 0 1 2 3; do
    (
        gpu=${GPUS[$lane]}
        w=${WS[$lane]}
        for wi in "${WIS[@]}"; do
            run_one "$w" "$wi" "$gpu"
        done
    ) &
done
wait
echo "[$(date +%H:%M:%S)] ALL DONE $(wc -l < log/planB2/progress.txt 2>/dev/null) 组"
