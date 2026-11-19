#!/bin/bash
# =============================================================================
# 补充实验：固定 sst-ext=0.35，vip-ext 0.50 → 1.60（步长 0.05），g ∈ {-16,-8,-4}
# 目的：主扫描窗口 [0.2,0.5] 内未出现陡峭相变，向外延伸以定位真实相变位置
# 用法: bash runner_v1_vip_line_g.sh [slots_per_gpu]
# =============================================================================
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pygenn52
export CUDA_PATH=/home/yangjinhao/CUDA/cuda-12.0
export CUDA_HOME=/home/yangjinhao/CUDA/cuda-12.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}
cd "$(dirname "$0")/.."

DURATION=500
EXT_SCALE=0.02
SST=0.35
DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
GPUS=(0 1 2 3 4 5 6 7 8 9)
SLOTS=${1:-2}
G_LIST="-16 -8 -4"

TAG="v1vline_$(date +%m%d_%H%M)"
mkdir -p log
TASKS="log/${TAG}_tasks.txt"
PROG="log/${TAG}_progress.log"
: > "$TASKS"; : > "$PROG"

VALS=$(python -c "print(' '.join('%.2f' % (0.50 + 0.05*i) for i in range(23)))")
for g in $G_LIST; do
    for v in $VALS; do
        echo "$g $v" >> "$TASKS"
    done
done
N=$(wc -l < "$TASKS")
NLANE=$(( ${#GPUS[@]} * SLOTS ))
echo "TAG=$TAG tasks=$N lanes=$NLANE"

run_one() {
    local gpu=$1 slot=$2 g=$3 v=$4
    local vn gsuf D
    vn=$(awk -v x="$v" 'BEGIN{printf "%g", x}')
    gsuf=""
    if [ "$g" != "-16" ]; then gsuf="_g${g}"; fi
    D="output/spike/spike_0.5s_AreaNum1_ext${EXT_SCALE}_vipext${vn}_sstext${SST}_balancedjson${gsuf}_GPU1"
    if [ -d "$D" ] && [ -n "$(ls -A "$D/V1" 2>/dev/null)" ]; then
        echo "SKIP g=$g v=$v" >> "$PROG"; return 0
    fi
    python CustomModel_MPI.py --duration "$DURATION" --AreaNum 1 --save-spike \
        --gpu-ids "$gpu" --compile-slot "$slot" --g "$g" --ext-scale "$EXT_SCALE" \
        --data-json "$DATA" --vip-ext-scale "$v" --sst-ext-scale "$SST" \
        > "log/run_${TAG}_g${g}_v${v}.out" 2>&1
    echo "DONE g=$g v=$v gpu=$gpu slot=$slot rc=$? $(date +%H:%M:%S)" >> "$PROG"
}

for li in $(seq 0 $((NLANE-1))); do
    gpu=${GPUS[$((li / SLOTS))]}
    slot=$((li % SLOTS))
    (
        awk -v l="$li" -v n="$NLANE" '((NR-1)%n)==l' "$TASKS" | while read -r g v; do
            run_one "$gpu" "$slot" "$g" "$v"
        done
        echo "LANE_DONE lane=$li gpu=$gpu slot=$slot" >> "$PROG"
    ) &
done
wait
echo "ALL DONE $(date +%H:%M:%S)  DONE=$(grep -c ^DONE "$PROG") SKIP=$(grep -c ^SKIP "$PROG")"
