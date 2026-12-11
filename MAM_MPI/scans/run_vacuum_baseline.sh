#!/bin/bash
# =============================================================================
# 真空载基线：w=0 且 wi=0（跨区兴奋与抑制权重全为 0）
#   A: AreaNum=1（仅 V1）—— 单皮层柱基线 + raster
#   B: AreaNum=8 —— 多区真空载，用于对比
#   1.5 s、g=-16、cc-gain=1、当前 ext 表
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log/vac

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"

run_one() {
    local n=$1 gpu=$2 tag=$3
    python CustomModel_MPI.py --duration 1500 --AreaNum "$n" --save-spike \
        --gpu-ids "$gpu" --compile-slot 0 --g -16 --ext-scale 0.02 \
        --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
        --tag "$tag" --w-cc 0 --w-cc-i 0 --cc-gain 1.0 \
        > "log/vac/${tag}.log" 2>&1
    echo "$tag areas=$n gpu=$gpu rc=$? $(date +%H:%M:%S)" >> log/vac/progress.txt
}

run_one 1 0 vac_v1 &
sleep 10
run_one 8 1 vac_8 &
wait
echo "[$(date +%H:%M:%S)] ALL DONE"
cat log/vac/progress.txt 2>/dev/null
