#!/bin/bash
# =============================================================================
# 对照实验：1mm2 数据（均匀外部输入 2036.3，未做 I->I 增强）在 g=-16 下的相变位置
# 目的：把 3396->1mm2（只改外部）与 1mm2->balance（只改 I->I）两处改动解耦
# 网格：sst-ext ∈ {0.30, 0.34} 固定，vip-ext 0.20 -> 1.00 步长 0.05（17 点 x 2 = 34 组）
# 用 --surface 1 加载 1mm2，模型名带 _surface1，避免与 balance 的 _balancedjson 目录冲突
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
GPUS=(0 1 2 3 4 5 6 7 8 9)
SLOTS=2

TAG="v1_1mm2_$(date +%m%d_%H%M)"
mkdir -p log
TASKS="log/${TAG}_tasks.txt"; PROG="log/${TAG}_progress.log"
: > "$TASKS"; : > "$PROG"

VALS=$(python -c "print(' '.join('%.2f' % (0.20 + 0.05*i) for i in range(17)))")
for s in 0.30 0.34; do
    for v in $VALS; do
        echo "$s $v" >> "$TASKS"
    done
done
N=$(wc -l < "$TASKS"); NLANE=$(( ${#GPUS[@]} * SLOTS ))
echo "TAG=$TAG tasks=$N lanes=$NLANE"

run_one() {
    local gpu=$1 slot=$2 s=$3 v=$4
    local vn sn D
    vn=$(awk -v x="$v" 'BEGIN{printf "%g", x}')
    sn=$(awk -v x="$s" 'BEGIN{printf "%g", x}')
    D="output/spike/spike_0.5s_AreaNum1_surface1_ext${EXT_SCALE}_vipext${vn}_sstext${sn}_GPU1"
    if [ -d "$D" ] && [ -n "$(ls -A "$D/V1" 2>/dev/null)" ]; then
        echo "SKIP s=$s v=$v" >> "$PROG"; return 0
    fi
    python CustomModel_MPI.py --duration "$DURATION" --AreaNum 1 --save-spike \
        --gpu-ids "$gpu" --compile-slot "$slot" --g -16 --ext-scale "$EXT_SCALE" \
        --surface 1 --vip-ext-scale "$v" --sst-ext-scale "$s" \
        > "log/run_${TAG}_s${s}_v${v}.out" 2>&1
    echo "DONE s=$s v=$v gpu=$gpu slot=$slot rc=$? $(date +%H:%M:%S)" >> "$PROG"
}

for li in $(seq 0 $((NLANE-1))); do
    gpu=${GPUS[$((li / SLOTS))]}
    slot=$((li % SLOTS))
    (
        awk -v l="$li" -v n="$NLANE" '((NR-1)%n)==l' "$TASKS" | while read -r s v; do
            run_one "$gpu" "$slot" "$s" "$v"
        done
        echo "LANE_DONE lane=$li" >> "$PROG"
    ) &
done
wait
echo "ALL DONE $(date +%H:%M:%S)  DONE=$(grep -c ^DONE "$PROG") SKIP=$(grep -c ^SKIP "$PROG")"
