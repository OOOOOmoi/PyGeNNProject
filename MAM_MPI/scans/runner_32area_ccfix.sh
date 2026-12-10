#!/bin/bash
# 32 区 + 修正 CC 结构 的运行
# 用法: bash runner_32area_ccfix.sh <duration_ms> <w> <wI_eff> <tag> [g] [gpu_list]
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
TAG=${4:-ccfix}
G=${5:--20}
GPUS=${6:-"0 1 2 3 4 5 6 7 8 9"}
CG=${7:-1.0}
DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"

echo "[$(date +%H:%M:%S)] start dur=$DUR w=$W wi=$WI g=$G cg=$CG tag=$TAG gpus=$GPUS"
python CustomModel_MPI.py --duration "$DUR" --AreaNum 32 --save-spike \
    --gpu-ids $GPUS --compile-slot 0 --g "$G" --ext-scale 0.02 \
    --data-json "$DATA" --ext-json output/ext_cal/ext_cal.json \
    --tag "$TAG" --w-cc "$W" --w-cc-i "$WI" --cc-gain "$CG"
echo "[$(date +%H:%M:%S)] EXIT=$? tag=$TAG"
