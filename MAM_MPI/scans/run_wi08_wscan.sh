#!/bin/bash
# =============================================================================
# wI=0.8 下的 w 扫描（含极端值），外加当前配置 (wI=2) 的对照
# 固定: 32 区 ccfix、g=-16、ext 标定表、2 s
# 变量: w 与 wI_eff（跨区->抑制性目标 = wI*w）
# 串行执行（机器上有其他用户占资源），只用 GPU 0-5
# =============================================================================
set -u
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log
GPUS="0 1 2 3 4 5"

run_one() {
    local w=$1 wi=$2 tag=$3
    echo "[$(date +%H:%M:%S)] >>> $tag  w=$w  wi_eff=$wi"
    bash scans/runner_32area_ccfix.sh 2000 "$w" "$wi" "$tag" -16 "$GPUS" \
        > "log/wi08_${tag}.log" 2>&1
    local rc=$?
    echo "[$(date +%H:%M:%S)] DONE $tag rc=$rc" >> log/wi08_progress.log
}

run_one 1.9  1.52  wi08_w1.9
run_one 5.0  4.0   wi08_w5
run_one 10.0 8.0   wi08_w10
run_one 20.0 16.0  wi08_w20
run_one 1.9  3.8   ref_w1.9_wi2

echo "[$(date +%H:%M:%S)] ALL DONE"
cat log/wi08_progress.log 2>/dev/null
