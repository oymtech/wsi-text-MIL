#!/bin/bash

# ===================== 配置项 =====================
# 要调优的模型
MODEL="PatchCaptionProtoSurv"

# 癌症类型（可多选）
CANCERS=("KIRC" "LUAD" "LUSC" "LIHC")
# 要搜索的参数组合
# 格式: PARAM1_VALUES=("val1" "val2" ...) PARAM2_VALUES=("val1" "val2" ...)
# 空数组表示使用YAML中的默认值，0是有效参数值
PROTO_WEIGHT_VALUES=()
PROTO_CONTRAST_WEIGHT_VALUES=(0.001 0.005 0.01)
PROTO_SCALE_VALUES=()

# 日志输出目录
LOG_DIR="./tuning_logs2"
# 最大GPU索引（0~6共7张卡）
MAX_GPU=7
# 每次使用1个GPU
GPU_NUM=1
# 并行启动间隔（秒）
START_DELAY=30
# ==================================================

# 创建日志目录
mkdir -p ${LOG_DIR}

# 函数：选择内存占用最低的GPU
select_best_gpu() {
    GPU_ID=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
             sort -t, -k2n | head -n ${GPU_NUM} | cut -d, -f1 | tr -d ' ')
    echo ${GPU_ID}
}

# 函数：生成临时配置文件（支持多参数）
generate_temp_config() {
    CANCER=$1
    PROTO_WEIGHT=$2
    PROTO_CONTRAST_WEIGHT=$3
    PROTO_SCALE=$4
    
    TEMP_CONFIG_DIR="configs/${CANCER}/tuning_temp"
    mkdir -p "$TEMP_CONFIG_DIR"
    
    # 复制原始配置
    BASE_CONFIG="configs/${CANCER}/${MODEL}.yaml"
    if [ ! -f "$BASE_CONFIG" ]; then
        echo "❌ 配置文件不存在: $BASE_CONFIG"
        return 1
    fi
    
    # 生成唯一文件名包含所有参数值
    PW_NAME=${PROTO_WEIGHT:-default}
    PCW_NAME=${PROTO_CONTRAST_WEIGHT:-default}
    PS_NAME=${PROTO_SCALE:-default}
    if [[ "$PROTO_CONTRAST_WEIGHT" == "default" ]]; then PCW_NAME="default"; fi
    if [[ "$PROTO_SCALE" == "default" ]]; then PS_NAME="default"; fi
    
    TEMP_CONFIG="${TEMP_CONFIG_DIR}/${MODEL}_pw${PW_NAME}_pcw${PCW_NAME}_ps${PS_NAME}.yaml"
    cp "$BASE_CONFIG" "$TEMP_CONFIG"
    
    # 替换参数值（仅当参数不是"default"或空时）
    if [[ "$PROTO_WEIGHT" != "" && "$PROTO_WEIGHT" != "default" ]]; then
        sed -i "s/proto_weight:.*/proto_weight: ${PROTO_WEIGHT}/" "$TEMP_CONFIG"
    fi
    if [[ "$PROTO_CONTRAST_WEIGHT" != "default" ]]; then
        sed -i "s/proto_contrast_weight:.*/proto_contrast_weight: ${PROTO_CONTRAST_WEIGHT}/" "$TEMP_CONFIG"
    fi
    if [[ "$PROTO_SCALE" != "default" ]]; then
        sed -i "s/proto_scale:.*/proto_scale: ${PROTO_SCALE}/" "$TEMP_CONFIG"
    fi
    
    echo "$TEMP_CONFIG"
}

echo "========================================"
echo "多参数组合搜索启动"
echo "模型：${MODEL}"
echo "癌症列表：${CANCERS[*]}"
echo "参数组合："
echo "  proto_weight: ${PROTO_WEIGHT_VALUES[*]}"
echo "  proto_contrast_weight: ${PROTO_CONTRAST_WEIGHT_VALUES[*]}"
echo "  proto_scale: ${PROTO_SCALE_VALUES[*]}"
echo "总实验数：$((${#PROTO_WEIGHT_VALUES[@]} * ${#PROTO_CONTRAST_WEIGHT_VALUES[@]} * ${#PROTO_SCALE_VALUES[@]}))"
echo "开始时间：$(date +'%Y-%m-%d %H:%M:%S')"
echo "========================================"
echo ""

# 清理函数（脚本退出时清理临时文件）
cleanup() {
    echo "清理临时配置文件..."
    for CANCER in "${CANCERS[@]}"; do
        rm -rf "configs/${CANCER}/tuning_temp"
    done
}
trap cleanup EXIT

# 主循环：癌症 × 参数组合
for CANCER in "${CANCERS[@]}"; do
    # 处理 proto_weight
    if [ ${#PROTO_WEIGHT_VALUES[@]} -eq 0 ]; then
        PW_VALUES=("")  # 空值表示使用YAML默认值
    else
        PW_VALUES=("${PROTO_WEIGHT_VALUES[@]}")
    fi
    
    # 处理 proto_contrast_weight  
    if [ ${#PROTO_CONTRAST_WEIGHT_VALUES[@]} -eq 0 ]; then
        PCW_VALUES=("default")  # 特殊标记表示使用YAML默认值
    else
        PCW_VALUES=("${PROTO_CONTRAST_WEIGHT_VALUES[@]}")
    fi
    
    # 处理 proto_scale
    if [ ${#PROTO_SCALE_VALUES[@]} -eq 0 ]; then
        PS_VALUES=("default")
    else
        PS_VALUES=("${PROTO_SCALE_VALUES[@]}")
    fi

    for PW in "${PW_VALUES[@]}"; do
        for PCW in "${PCW_VALUES[@]}"; do
            for PS in "${PS_VALUES[@]}"; do
                # 跳过全默认的情况（至少需要一个参数被指定）
                if [[ "$PW" == "" && "$PCW" == "default" && "$PS" == "default" ]]; then
                    continue
                fi
                
                echo "========================================"
                echo "任务：${MODEL} | ${CANCER}"
                
                # 构建参数显示字符串
                PARAM_STR=""
                if [[ "$PW" != "" ]]; then
                    PARAM_STR="proto_weight=${PW}"
                fi
                if [[ "$PCW" != "default" ]]; then
                    if [[ "$PARAM_STR" != "" ]]; then PARAM_STR="$PARAM_STR, "; fi
                    PARAM_STR="$PARAM_STR proto_contrast_weight=${PCW}"
                fi
                if [[ "$PS" != "default" ]]; then
                    if [[ "$PARAM_STR" != "" ]]; then PARAM_STR="$PARAM_STR, "; fi
                    PARAM_STR="$PARAM_STR proto_scale=${PS}"
                fi
                echo "参数：$PARAM_STR"
                echo "时间：$(date +'%Y-%m-%d %H:%M:%S')"
                echo "========================================"

                # 生成临时配置文件
                TEMP_CONFIG=$(generate_temp_config "$CANCER" "$PW" "$PCW" "$PS")
                if [ $? -ne 0 ]; then
                    echo "❌ 生成配置文件失败，跳过"
                    continue
                fi
                echo "✅ 临时配置：${TEMP_CONFIG}"

                # 自动选最优GPU
                GPU_ID=$(select_best_gpu)
                if [ -z "${GPU_ID}" ]; then
                    echo "❌ 无可用GPU，跳过"
                    continue
                fi
                echo "✅ 选中GPU：${GPU_ID}"

                # 日志文件名
                if [[ "$PW" == "" ]]; then PW_LOG="default"; else PW_LOG="$PW"; fi
                if [[ "$PCW" == "default" ]]; then PCW_LOG="default"; else PCW_LOG="$PCW"; fi  
                if [[ "$PS" == "default" ]]; then PS_LOG="default"; else PS_LOG="$PS"; fi
                
                LOG_FILE="${LOG_DIR}/${MODEL}_${CANCER}_pw${PW_LOG}_pcw${PCW_LOG}_ps${PS_LOG}_GPU${GPU_ID}_$(date +'%Y%m%d_%H%M%S').log"

                # 后台启动训练
                echo "🚀 启动训练，日志：${LOG_FILE}"
                
                CUSTOM_CONFIG="$TEMP_CONFIG" nohup python main.py \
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
    done
done

echo "========================================"
echo "🎉 所有多参数调优任务已全部提交！"
echo "📂 日志目录：${LOG_DIR}"
echo "🔍 查看运行：ps -ef | grep python | grep main.py"
echo "🎮 查看GPU：nvidia-smi"
echo "========================================"

# 提示结果分析
echo ""
echo "📊 实验完成后，使用以下命令提取结果："
echo "# 查看所有proto_weight相关结果"
echo "grep \"Mean c-index:\" ${LOG_DIR}/*pw*"
echo ""
echo "# 查看特定组合结果"
echo "grep \"Mean c-index:\" ${LOG_DIR}/*pw0.1*pcw0.01*ps1.0*"