#!/bin/bash
# =============================================================================
# 双区探针：V1 + V2，检验跨区通路是否真的把电流送进膜电位
# 只跑 2 个 worker，1 张卡，1 s —— 用来隔离"跨区突触到底有没有作用"
# w = 1 / 100 / 1000（wI=0.8，即抑制性目标 = 0.8w）
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1

DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"

for spec in "100:1:p2x_w100_wi1" "1000:1:p2x_w1000_wi1" "10000:1:p2x_w10000_wi1"; do
    W=${spec%%:*}
    rest=${spec#*:}
    WI=${rest%%:*}
    TAG=${rest#*:}
    echo "[$(date +%H:%M:%S)] >>> $TAG w=$W wi=$WI"
    python CustomModel_MPI.py --duration 1000 --AreaNum 2 --save-spike \
        --gpu-ids 0 --compile-slot 0 --g -16 --ext-scale 0.02 \
        --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
        --tag "$TAG" --w-cc "$W" --w-cc-i "$WI"
    echo "[$(date +%H:%M:%S)] DONE $TAG rc=$?"
done
