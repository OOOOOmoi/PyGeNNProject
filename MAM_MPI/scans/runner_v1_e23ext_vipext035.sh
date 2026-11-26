#!/bin/bash
# =============================================================================
# E23 外部驱动扫描（低 vip/sst 条件）
# 固定: g=-10, vip-ext=0.35, sst-ext=0.35, ext=0.02, balance, 10 s
# 变量: --e23-ext-scale（默认含 1.8 主点）
# 用法: bash runner_v1_e23ext_vipext035.sh "0.7 1 1.3 1.6 1.8 2.2"
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI

LIST=${1:-"0.7 1 1.3 1.6 1.8 2.2"}
DURATION=10000
DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
TAG="e23ext035_$(date +%m%d_%H%M)"
mkdir -p log

i=0
for k in $LIST; do
    gpu=$i
    suf=""
    if [ "$k" != "1" ]; then suf="_e23ext${k}"; fi
    D="output/spike/spike_10.0s_AreaNum1_ext0.02_vipext0.35_sstext0.35_balancedjson_g-10${suf}_GPU1"
    if [ -d "$D" ] && [ -n "$(ls -A "$D/V1" 2>/dev/null)" ]; then
        echo "SKIP e23ext=$k (exists, $D)"; i=$((i+1)); continue
    fi
    echo "[GPU $gpu] e23ext=$k"
    (
        python CustomModel_MPI.py --duration $DURATION --AreaNum 1 --save-spike \
            --gpu-ids $gpu --compile-slot 0 --g -10 --ext-scale 0.02 \
            --data-json "$DATA" --vip-ext-scale 0.35 --sst-ext-scale 0.35 \
            --e23-ext-scale "$k" > "log/run_${TAG}_e23ext${k}.out" 2>&1
        echo "DONE e23ext=$k rc=$? $(date +%H:%M:%S)" >> "log/${TAG}_progress.log"
    ) &
    i=$((i+1))
    sleep 2
done
wait
echo "ALL DONE $(date +%H:%M:%S)"
cat "log/${TAG}_progress.log" 2>/dev/null
