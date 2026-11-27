#!/bin/bash
# 32 区生产运行：w=1.9（亚稳态）与 w=1.0（对照，wI=1 与论文一致）
# 两组并行，各 32 worker，共 64 worker / 10 GPU
set -u
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
mkdir -p log

nohup bash scans/runner_32area_pilot.sh 10000 1.9 3.8 prod_w1.9 > log/prod32_w19.log 2>&1 &
P1=$!
sleep 30
nohup bash scans/runner_32area_pilot.sh 10000 1.0 1.0 prod_w1.0 > log/prod32_w10.log 2>&1 &
P2=$!
echo "PID w1.9=$P1  w1.0=$P2"
wait $P1; echo "w1.9 done rc=$? $(date +%H:%M:%S)"
wait $P2; echo "w1.0 done rc=$? $(date +%H:%M:%S)"
