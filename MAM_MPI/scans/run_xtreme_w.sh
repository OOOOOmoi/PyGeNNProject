#!/bin/bash
# =============================================================================
# 极端 w 探测：w = 100 / 1000 / 10000（wI=0.8）
# 固定: 32 区 ccfix、g=-16、ext 标定表；时长压到 1 s 以控制输出体积
# 目的: 判断跨区通路是否存在有效作用（若三组都无变化 = 通路未生效）
# =============================================================================
set -u
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log
GPUS="0 1 2 3 4 5"

run_one() {
    local w=$1 wi=$2 tag=$3
    echo "[$(date +%H:%M:%S)] >>> $tag  w=$w  wi_eff=$wi"
    bash scans/runner_32area_ccfix.sh 1000 "$w" "$wi" "$tag" -16 "$GPUS" \
        > "log/xtreme_${tag}.log" 2>&1
    echo "[$(date +%H:%M:%S)] DONE $tag rc=$?" >> log/xtreme_progress.log
    du -sh "output/spike/spike_1.0s_AreaNum32_ext0.02_balancedjson_${tag}_w${w}_wi${wi}_extcal_GPU6" 2>/dev/null
}

run_one 100    80    xt_w100
run_one 1000   800   xt_w1000
run_one 10000  8000  xt_w10000

echo "[$(date +%H:%M:%S)] ALL DONE"
cat log/xtreme_progress.log 2>/dev/null
