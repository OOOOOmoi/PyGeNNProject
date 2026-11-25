#!/bin/bash
# =============================================================================
# E23 分层放大扫描：g=-10, vip-ext=1, sst-ext=1, ext=0.02, balance 数据, 10 s
# 目的：找出让 L2/3 兴奋性群体离开 DOWN 态所需的 E->E 放大倍数
# 用法: bash runner_v1_e23_scan.sh "1 2 4 8"
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd "$(dirname "$0")/.."

LIST=${1:-"1 2 4 8"}
DURATION=10000
DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
TAG="e23scan_$(date +%m%d_%H%M)"
mkdir -p log

i=0
for k in $LIST; do
    gpu=$i
    suf=""
    if [ "$k" != "1" ]; then suf="_e23ee${k}"; fi
    D="output/spike/spike_10.0s_AreaNum1_balancedjson_g-10${suf}_GPU1"
    if [ -d "$D" ] && [ -n "$(ls -A "$D/V1" 2>/dev/null)" ]; then
        echo "SKIP e23ee=$k (exists)"; i=$((i+1)); continue
    fi
    echo "[GPU $gpu] e23ee=$k"
    (
        python CustomModel_MPI.py --duration $DURATION --AreaNum 1 --save-spike \
            --gpu-ids $gpu --compile-slot 0 --g -10 --ext-scale 0.02 \
            --data-json "$DATA" --vip-ext-scale 1 --sst-ext-scale 1 \
            --e23-ee-scale "$k" > "log/run_${TAG}_e23ee${k}.out" 2>&1
        echo "DONE e23ee=$k rc=$? $(date +%H:%M:%S)" >> "log/${TAG}_progress.log"
    ) &
    i=$((i+1))
done
wait
echo "ALL DONE $(date +%H:%M:%S)"
cat "log/${TAG}_progress.log" 2>/dev/null
