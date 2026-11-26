#!/bin/bash
# =============================================================================
# 清理脚本（先 dry-run 核对，再加 --go 执行）
#   1) 删除全部 spike_0.5s_* 原始目录
#   2) 删除 15 个高态无效 10 s 目录（e23ee>=4.5、g=-10 下 e23ext>=4）
#   3) 删除 data_4.5T 全部内容
# 保留：26 个有效 10 s 目录
# =============================================================================
set -u
cd /home/yangjinhao/PyGeNNProject/MAM_MPI || exit 1
GO=${1:-}

# ---- 15 个高态无效 10 s 目录（显式列举，避免误伤）----
BAD10=(
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ee4.5_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ee4.8_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ee5_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ee6_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ee7_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ee8_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ext4_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ext6_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ext8_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ext12_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ext20_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ext50_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ext100_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ext200_GPU1"
  "output/spike/spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10_e23ext400_GPU1"
)

# ---- 0.5 s 目录 ----
mapfile -t HALF < <(ls -d output/spike/spike_0.5s_* 2>/dev/null)

echo "=== 命中统计 ==="
echo "0.5 s 目录      : ${#HALF[@]}"
if [ ${#HALF[@]} -gt 0 ]; then
  printf "0.5 s 体积      : %.1f GB\n" "$(du -sm "${HALF[@]}" 2>/dev/null | awk '{s+=$1} END {print s/1024}')"
fi

FOUND=()
for d in "${BAD10[@]}"; do [ -d "$d" ] && FOUND+=("$d"); done
echo "高态 10 s 目录  : ${#FOUND[@]} / 15"
if [ ${#FOUND[@]} -gt 0 ]; then
  printf "高态 10 s 体积  : %.1f GB\n" "$(du -sm "${FOUND[@]}" 2>/dev/null | awk '{s+=$1} END {print s/1024}')"
fi

echo "data_4.5T       : $(du -sm data_4.5T 2>/dev/null | awk '{printf "%.0f GB", $1/1024}')"
echo
echo "=== 保留的 10 s 目录 ==="
ls -d output/spike/spike_10.0s_* 2>/dev/null | grep -v -F -f <(printf "%s\n" "${BAD10[@]}") | sed 's|output/spike/||'
echo

if [ "$GO" != "--go" ]; then
  echo "[DRY-RUN] 未删除任何文件。确认后执行: bash $0 --go"
  exit 0
fi

echo "=== 开始删除 ==="
LOG="log/cleanup_$(date +%m%d_%H%M).log"
{
  echo "# cleanup $(date)"
  if [ ${#HALF[@]} -gt 0 ]; then rm -rf "${HALF[@]}"; echo "removed 0.5s: ${#HALF[@]}"; fi
  if [ ${#FOUND[@]} -gt 0 ]; then rm -rf "${FOUND[@]}"; echo "removed bad10: ${#FOUND[@]}"; fi
  rm -rf data_4.5T/compress data_4.5T/0.0-10.0ms data_4.5T/decompress_convert.py data_4.5T/README.md data_4.5T
  echo "removed data_4.5T"
} 2>&1 | tee "$LOG"

echo
echo "=== 删除后 ==="
df -h /home | tail -1
echo "剩余 spike 目录: $(ls -d output/spike/*/ 2>/dev/null | wc -l)"
du -sh output/spike 2>/dev/null
