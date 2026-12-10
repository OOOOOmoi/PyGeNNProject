#!/bin/bash
# =============================================================================
# 量纲修正后（--cc-gain 1，跨区权重与区内同量纲）的 8 区探针
#   A: w=1.9  wi=0.8   （当前配置，修正后）
#   B: w=1.9  wi=0     （跨区抑制全关）
#   C: w=1.0  wi=0.8   （用户指定）
# 固定: AreaNum=8 (V1,V2,VP,V3,V3A,MT,V4t,V4)、1.5 s、g=-16、当前 ext 表
# 三组并行，各占一张卡（独立编译目录）
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log/cg1

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"

run_one() {
    local w=$1 wi=$2 gpu=$3
    local tag="cg1_w${w}_wi${wi}"
    python CustomModel_MPI.py --duration 1500 --AreaNum 8 --save-spike \
        --gpu-ids "$gpu" --compile-slot 0 --g -16 --ext-scale 0.02 \
        --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
        --tag "$tag" --w-cc "$w" --w-cc-i "$wi" --cc-gain 1.0 \
        > "log/cg1/${tag}.log" 2>&1
    echo "$tag gpu=$gpu rc=$? $(date +%H:%M:%S)" >> log/cg1/progress.txt
}

run_one 1.9 0.8 0 &
sleep 10
run_one 1.9 0.0 1 &
sleep 10
run_one 1.0 0.8 2 &

wait
echo "[$(date +%H:%M:%S)] ALL DONE"
cat log/cg1/progress.txt 2>/dev/null
