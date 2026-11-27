#!/bin/bash
# =============================================================================
# 32 区全模型试跑
# 用法: bash runner_32area_pilot.sh <duration_ms> <w> <wI_eff> <tag>
#   w     : 跨区兴奋性权重倍率（论文 w）
#   wI_eff: 跨区抑制性权重倍率（论文 wI*w，w=1.9 -> 3.8）
# =============================================================================
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1

DUR=${1:-2000}
W=${2:-1.9}
WI=${3:-3.8}
TAG=${4:-pilot}

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
GPUS="0 1 2 3 4 5 6 7 8 9"

echo "[$(date +%H:%M:%S)] start dur=$DUR w=$W wi=$WI tag=$TAG gpus=$GPUS"
python CustomModel_MPI.py --duration "$DUR" --AreaNum 32 --save-spike \
    --gpu-ids $GPUS --compile-slot 0 --g -20 --ext-scale 0.02 \
    --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
    --w-cc "$W" --w-cc-i "$WI"
echo "[$(date +%H:%M:%S)] EXIT=$? tag=$TAG"
