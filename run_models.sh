#!/bin/bash

# ===================== 配置项 =====================
# 模型列表（可多选）
# MODELS=("MambaMILv2" "CaptionMambaMILv2" "PatchCaption" "PatchCaptionGuided" "ReportMLP")
MODELS=("PatchCaptionProtoSurv")
# 癌症类型（可多选！！！）
CANCERS=("LUAD" "LUAD" "LUAD" "LUAD" "LUAD" "LUAD")  #  "LIHC" "LUSC" "LUAD" 
# 日志输出目录
LOG_DIR="./tuning_logs2"
# 最大GPU索引（0~6共7张卡）
MAX_GPU=7
# 每次使用1个GPU
GPU_NUM=1
# 并行启动间隔（秒，避免GPU瞬间占满）
START_DELAY=20
# ==================================================

# 创建日志目录
mkdir -p ${LOG_DIR}

# 函数：选择内存占用最低的GPU
select_best_gpu() {
    GPU_ID=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
             sort -t, -k2n | head -n ${GPU_NUM} | cut -d, -f1 | tr -d ' ')
    echo ${GPU_ID}
}

echo "========================================"
echo "批量训练启动"
echo "模型列表：${MODELS[*]}"
echo "癌症列表：${CANCERS[*]}"
echo "开始时间：$(date +'%Y-%m-%d %H:%M:%S')"
echo "========================================"
echo ""

# 双层循环：模型 × 癌症
for MODEL in "${MODELS[@]}"; do
  for CANCER in "${CANCERS[@]}"; do
    echo "========================================"
    echo "任务：${MODEL} | ${CANCER}"
    echo "时间：$(date +'%Y-%m-%d %H:%M:%S')"
    echo "========================================"

    # 自动选最优GPU
    GPU_ID=$(select_best_gpu)
    if [ -z "${GPU_ID}" ]; then
      echo "❌ 无可用GPU，跳过"
      continue
    fi
    echo "✅ 选中GPU：${GPU_ID}"

    # 日志文件名（包含 模型+癌症+GPU+时间，绝对不重复）
    LOG_FILE="${LOG_DIR}/${MODEL}_${CANCER}_GPU${GPU_ID}_$(date +'%Y%m%d_%H%M%S').log"

    # 后台启动训练
    echo "🚀 启动训练，日志：${LOG_FILE}"
    nohup python main.py \
      --gpu ${GPU_ID} \
      --cancer ${CANCER} \
      --model_name ${MODEL} > ${LOG_FILE} 2>&1 &

    PID=$!
    echo "✅ 启动成功，PID：${PID}"
    echo "📄 日志：${LOG_FILE}"

    # 间隔一下，避免并行冲突
    sleep ${START_DELAY}
    echo ""
  done
done

echo "========================================"
echo "🎉 所有任务已全部提交！"
echo "📂 日志目录：${LOG_DIR}"
echo "🔍 查看运行：ps -ef | grep python | grep main.py"
echo "🎮 查看GPU：nvidia-smi"
echo "========================================"