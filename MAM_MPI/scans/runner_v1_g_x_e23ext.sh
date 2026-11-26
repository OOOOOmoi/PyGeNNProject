#!/bin/bash
# =============================================================================
# g x e23ext 二维小网格
# 固定: vip-ext=0.35, sst-ext=0.35, ext=0.02, balance, 10 s
# 变量: g 与 --e23-ext-scale
# 用法: bash runner_v1_g_x_e23ext.sh "-16:1.8 -16:4 -20:1.8 -20:4 -24:1.8 -24:4"
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI

LIST=${1:-"-16:1.8 -16:4 -20:1.8 -20:4 -24:1.8 -24:4"}
DURATION=10000
DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
TAG="gE23_$(date +%m%d_%H%M)"
mkdir -p log

i=0
for pair in $LIST; do
    g=${pair%%:*}
    k=${pair##*:}
    gpu=$i
    gsuf=""
    if [ "$g" != "-16" ]; then gsuf="_g${g}"; fi
    ksuf=""
    if [ "$k" != "1" ]; then ksuf="_e23ext${k}"; fi
    D="output/spike/spike_10.0s_AreaNum1_ext0.02_vipext0.35_sstext0.35_balancedjson${gsuf}${ksuf}_GPU1"
    if [ -d "$D" ] && [ -n "$(ls -A "$D/V1" 2>/dev/null)" ]; then
        echo "SKIP g=$g e23ext=$k (exists)"; i=$((i+1)); continue
    fi
    echo "[GPU $gpu] g=$g e23ext=$k"
    (
        python CustomModel_MPI.py --duration $DURATION --AreaNum 1 --save-spike \
            --gpu-ids $gpu --compile-slot 0 --g "$g" --ext-scale 0.02 \
            --data-json "$DATA" --vip-ext-scale 0.35 --sst-ext-scale 0.35 \
            --e23-ext-scale "$k" > "log/run_${TAG}_g${g}_e23ext${k}.out" 2>&1
        echo "DONE g=$g e23ext=$k rc=$? $(date +%H:%M:%S)" >> "log/${TAG}_progress.log"
    ) &
    i=$((i+1))
    sleep 2
done
wait
echo "ALL DONE $(date +%H:%M:%S)"
cat "log/${TAG}_progress.log" 2>/dev/null
