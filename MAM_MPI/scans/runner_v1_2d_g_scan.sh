#!/bin/bash
# =============================================================================
# V1 单区：vip-ext × sst-ext 二维扫描，g ∈ {-16, -8, -4}
# 数据: default_Data_Model__balanced_1.0mm2.json (balance 版本)
# 固定: ext-scale=0.02 (与既有相变扫描框架一致), duration=500ms
# 网格: vip, sst ∈ [0.20, 0.50] 步长 0.02 → 16×16 per g, 共 768 组合
# 并行: 10 GPU × 2 slot = 20 条 lane，同卡两进程各用独立编译目录
# 用法: bash runner_v1_2d_g_scan.sh [slots_per_gpu]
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
DATA="model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
GPUS=(0 1 2 3 4 5 6 7 8 9)
SLOTS=${1:-2}
G_LIST="-16 -8 -4"

TAG="v1g2d_$(date +%m%d_%H%M)"
mkdir -p log
TASKS="log/${TAG}_tasks.txt"
PROG="log/${TAG}_progress.log"
: > "$TASKS"
: > "$PROG"

VALS=$(python -c "print(' '.join('%.2f' % (0.20 + 0.02*i) for i in range(16)))")

for g in $G_LIST; do
    for v in $VALS; do
        for s in $VALS; do
            echo "$g $v $s" >> "$TASKS"
        done
    done
done
N=$(wc -l < "$TASKS")
NLANE=$(( ${#GPUS[@]} * SLOTS ))
echo "TAG=$TAG  tasks=$N  lanes=$NLANE (${#GPUS[@]} GPU x $SLOTS slot)"
echo "tasks file: $TASKS"

run_one() {
    local gpu=$1 slot=$2 g=$3 v=$4 s=$5
    local vn sn gsuf D
    vn=$(awk -v x="$v" 'BEGIN{printf "%g", x}')
    sn=$(awk -v x="$s" 'BEGIN{printf "%g", x}')
    gsuf=""
    if [ "$g" != "-16" ]; then gsuf="_g${g}"; fi
    D="output/spike/spike_0.5s_AreaNum1_ext${EXT_SCALE}_vipext${vn}_sstext${sn}_balancedjson${gsuf}_GPU1"
    if [ -d "$D" ] && [ -n "$(ls -A "$D/V1" 2>/dev/null)" ]; then
        echo "SKIP g=$g v=$v s=$s (exists)" >> "$PROG"
        return 0
    fi
    python CustomModel_MPI.py --duration "$DURATION" --AreaNum 1 --save-spike \
        --gpu-ids "$gpu" --compile-slot "$slot" --g "$g" --ext-scale "$EXT_SCALE" \
        --data-json "$DATA" --vip-ext-scale "$v" --sst-ext-scale "$s" \
        > "log/run_${TAG}_g${g}_v${v}_s${s}.out" 2>&1
    local rc=$?
    echo "DONE g=$g v=$v s=$s gpu=$gpu slot=$slot rc=$rc $(date +%H:%M:%S)" >> "$PROG"
    return $rc
}

for li in $(seq 0 $((NLANE-1))); do
    gpu=${GPUS[$((li / SLOTS))]}
    slot=$((li % SLOTS))
    (
        awk -v l="$li" -v n="$NLANE" '((NR-1)%n)==l' "$TASKS" | while read -r g v s; do
            run_one "$gpu" "$slot" "$g" "$v" "$s"
        done
        echo "LANE_DONE lane=$li gpu=$gpu slot=$slot $(date +%H:%M:%S)" >> "$PROG"
    ) &
done

wait
echo "ALL DONE $(date +%H:%M:%S)"
echo "DONE_COUNT=$(grep -c '^DONE' "$PROG")  SKIP_COUNT=$(grep -c '^SKIP' "$PROG")"
