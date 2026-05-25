#!/bin/bash

# ===================== 配置项 =====================
# 支持的模型列表
MODELS=("PatchCaption")
# 癌症类型
CANCER="LUSC"
# 日志输出目录
LOG_DIR="./model_logs2"
# 最大GPU数量（7张卡，索引0-6）
MAX_GPU=7
# 每次选择1个GPU运行
GPU_NUM=1

# 【新增】dropout1 调参候选值列表（根据你的需求调整）
DROPOUT1_VALUES=(0.6)
# ==================================================

# 创建日志目录
mkdir -p ${LOG_DIR}

# 定义函数：选择内存占用最低的1个GPU
select_best_gpu() {
    GPU_ID=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
             sort -t, -k2n | head -n ${GPU_NUM} | cut -d, -f1)
    echo ${GPU_ID}
}

# 遍历所有模型
for MODEL in "${MODELS[@]}"; do
    # 遍历所有 dropout1 值
    for DROPOUT1 in "${DROPOUT1_VALUES[@]}"; do
        echo "========================================"
        echo "开始运行模型: ${MODEL}, dropout1: ${DROPOUT1}"
        echo "运行时间: $(date +'%Y-%m-%d %H:%M:%S')"
        echo "========================================"
        
        # 选择最优的1个GPU
        echo "正在选择内存占用最低的GPU..."
        GPU_ID=$(select_best_gpu)
        if [ -z "${GPU_ID}" ]; then
            echo "错误：无法获取可用GPU，跳过模型${MODEL} (dropout1=${DROPOUT1})"
            continue
        fi
        echo "选中的GPU: ${GPU_ID}"
        
        # 构建日志文件名（包含 dropout1 值）
        LOG_FILE="${LOG_DIR}/${MODEL}_${CANCER}_dropout1_${DROPOUT1}_GPU${GPU_ID}_$(date +'%Y%m%d_%H%M%S').log"
        
        # 启动训练（新增 --dropout1 参数）
        echo "启动模型训练，日志文件: ${LOG_FILE}"
        nohup python main.py \
            --gpu ${GPU_ID} \
            --cancer ${CANCER} \
            --model_name ${MODEL} \
            --dropout1 ${DROPOUT1} > ${LOG_FILE} 2>&1 &
        
        # 记录进程ID
        PID=$!
        echo "模型${MODEL} (dropout1=${DROPOUT1}) 启动成功，进程ID: ${PID}"
        echo "日志输出到: ${LOG_FILE}"
        
        # 短延迟避免GPU竞争
        sleep 20 
        
        echo "----------------------------------------"
        echo ""
    done
done

echo "所有模型（不同dropout1值）已提交运行！"
echo "日志目录: ${LOG_DIR}"
echo "查看运行状态：ps -ef | grep python | grep main.py"
echo "查看GPU占用：nvidia-smi"