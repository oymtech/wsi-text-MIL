#!/bin/bash

# ===================== 配置项 =====================
# 要调优的模型
MODEL="PatchCaptionProtoSurv"

# 癌症类型（可多选）
CANCERS=("KIRC" "LUAD" "LUSC" "LIHC")

# 要搜索的参数组合
# 空数组表示使用 YAML 中的默认值
# 注意：0 是有效参数值，不要用空字符串表示 0
PROTO_WEIGHT_VALUES=()
PROTO_CONTRAST_WEIGHT_VALUES=(0.001 0.005 0.01)
PROTO_SCALE_VALUES=()

# 日志输出目录
LOG_DIR="./tuning_logs2"

# 每次使用1个GPU
GPU_NUM=1

# 启动间隔（秒），避免瞬间抢 CPU / IO / GPU
START_DELAY=60

# 最大同时运行任务数
# 实际 DataLoader worker 数 ≈ MAX_PARALLEL_TASKS × num_workers
# 如果每个任务 num_workers=4，MAX_PARALLEL_TASKS=3 就约等于 12 个 worker
MAX_PARALLEL_TASKS=6

# 动态队列检查间隔（秒）
CHECK_INTERVAL=60
# ==================================================


mkdir -p "${LOG_DIR}"


# 函数：选择显存占用最低的GPU
select_best_gpu() {
    GPU_ID=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
             sort -t, -k2n | head -n "${GPU_NUM}" | cut -d, -f1 | tr -d ' ')
    echo "${GPU_ID}"
}


# 函数：生成临时配置文件
generate_temp_config() {
    CANCER=$1
    PROTO_WEIGHT=$2
    PROTO_CONTRAST_WEIGHT=$3
    PROTO_SCALE=$4

    TEMP_CONFIG_DIR="configs/${CANCER}/tuning_temp"
    mkdir -p "${TEMP_CONFIG_DIR}"

    BASE_CONFIG="configs/${CANCER}/${MODEL}.yaml"
    if [ ! -f "${BASE_CONFIG}" ]; then
        echo "❌ 配置文件不存在: ${BASE_CONFIG}" >&2
        return 1
    fi

    # 统一使用 default 表示不修改 YAML 默认值
    PW_NAME="${PROTO_WEIGHT}"
    PCW_NAME="${PROTO_CONTRAST_WEIGHT}"
    PS_NAME="${PROTO_SCALE}"

    TEMP_CONFIG="${TEMP_CONFIG_DIR}/${MODEL}_pw${PW_NAME}_pcw${PCW_NAME}_ps${PS_NAME}.yaml"
    cp "${BASE_CONFIG}" "${TEMP_CONFIG}"

    # 只有不是 default 时才覆盖 YAML 参数
    if [[ "${PROTO_WEIGHT}" != "default" ]]; then
        sed -i "s/proto_weight:.*/proto_weight: ${PROTO_WEIGHT}/" "${TEMP_CONFIG}"
    fi

    if [[ "${PROTO_CONTRAST_WEIGHT}" != "default" ]]; then
        sed -i "s/proto_contrast_weight:.*/proto_contrast_weight: ${PROTO_CONTRAST_WEIGHT}/" "${TEMP_CONFIG}"
    fi

    if [[ "${PROTO_SCALE}" != "default" ]]; then
        sed -i "s/proto_scale:.*/proto_scale: ${PROTO_SCALE}/" "${TEMP_CONFIG}"
    fi

    echo "${TEMP_CONFIG}"
}


# 函数：刷新正在运行的 PID 列表
refresh_running_pids() {
    NEW_PIDS=()
    FINISHED_COUNT=0

    for PID in "${PIDS[@]}"; do
        if kill -0 "${PID}" 2>/dev/null; then
            NEW_PIDS+=("${PID}")
        else
            wait "${PID}" 2>/dev/null
            FINISHED_COUNT=$((FINISHED_COUNT + 1))
            echo "✅ 任务 PID=${PID} 已完成"
        fi
    done

    PIDS=("${NEW_PIDS[@]}")
    RUNNING_TASKS=${#PIDS[@]}
}


# 函数：如果并发数达到上限，则等待直到至少有一个空位
wait_for_available_slot() {
    while [ "${RUNNING_TASKS}" -ge "${MAX_PARALLEL_TASKS}" ]; do
        echo "========================================"
        echo "当前并发任务数已达上限：${RUNNING_TASKS}/${MAX_PARALLEL_TASKS}"
        echo "等待任意任务完成后再提交新任务..."
        echo "当前 PIDs: ${PIDS[*]}"
        echo "检查时间：$(date +'%Y-%m-%d %H:%M:%S')"
        echo "========================================"

        refresh_running_pids

        if [ "${RUNNING_TASKS}" -ge "${MAX_PARALLEL_TASKS}" ]; then
            sleep "${CHECK_INTERVAL}"
        fi
    done
}


# 清理函数
cleanup() {
    echo ""
    echo "清理临时配置文件..."
    for CANCER in "${CANCERS[@]}"; do
        rm -rf "configs/${CANCER}/tuning_temp"
    done
}
trap cleanup EXIT


# 统一处理参数数组：空数组表示 default
if [ ${#PROTO_WEIGHT_VALUES[@]} -eq 0 ]; then
    PW_VALUES=("default")
else
    PW_VALUES=("${PROTO_WEIGHT_VALUES[@]}")
fi

if [ ${#PROTO_CONTRAST_WEIGHT_VALUES[@]} -eq 0 ]; then
    PCW_VALUES=("default")
else
    PCW_VALUES=("${PROTO_CONTRAST_WEIGHT_VALUES[@]}")
fi

if [ ${#PROTO_SCALE_VALUES[@]} -eq 0 ]; then
    PS_VALUES=("default")
else
    PS_VALUES=("${PROTO_SCALE_VALUES[@]}")
fi


# 计算总实验数
TOTAL_EXP=$((${#CANCERS[@]} * ${#PW_VALUES[@]} * ${#PCW_VALUES[@]} * ${#PS_VALUES[@]}))

# 如果所有参数都是 default，会被跳过，因此总实验数要减 1 组对应的癌种数
if [ ${#PW_VALUES[@]} -eq 1 ] && [[ "${PW_VALUES[0]}" == "default" ]] && \
   [ ${#PCW_VALUES[@]} -eq 1 ] && [[ "${PCW_VALUES[0]}" == "default" ]] && \
   [ ${#PS_VALUES[@]} -eq 1 ] && [[ "${PS_VALUES[0]}" == "default" ]]; then
    TOTAL_EXP=0
fi


echo "========================================"
echo "多参数组合搜索启动"
echo "模型：${MODEL}"
echo "癌症列表：${CANCERS[*]}"
echo "参数组合："
echo "  proto_weight: ${PW_VALUES[*]}"
echo "  proto_contrast_weight: ${PCW_VALUES[*]}"
echo "  proto_scale: ${PS_VALUES[*]}"
echo "总实验数：${TOTAL_EXP}"
echo "最大并发任务数：${MAX_PARALLEL_TASKS}"
echo "启动间隔：${START_DELAY}s"
echo "检查间隔：${CHECK_INTERVAL}s"
echo "开始时间：$(date +'%Y-%m-%d %H:%M:%S')"
echo "========================================"
echo ""


# 动态队列状态
PIDS=()
RUNNING_TASKS=0
TOTAL_SUBMITTED=0


# 主循环：癌症 × 参数组合
for CANCER in "${CANCERS[@]}"; do
    for PW in "${PW_VALUES[@]}"; do
        for PCW in "${PCW_VALUES[@]}"; do
            for PS in "${PS_VALUES[@]}"; do

                # 跳过全默认组合
                if [[ "${PW}" == "default" && "${PCW}" == "default" && "${PS}" == "default" ]]; then
                    continue
                fi

                # 如果当前并发满了，先等到有空位
                wait_for_available_slot

                echo "========================================"
                echo "准备任务：${MODEL} | ${CANCER}"

                PARAM_STR=""
                if [[ "${PW}" != "default" ]]; then
                    PARAM_STR="proto_weight=${PW}"
                fi

                if [[ "${PCW}" != "default" ]]; then
                    if [[ "${PARAM_STR}" != "" ]]; then
                        PARAM_STR="${PARAM_STR}, "
                    fi
                    PARAM_STR="${PARAM_STR}proto_contrast_weight=${PCW}"
                fi

                if [[ "${PS}" != "default" ]]; then
                    if [[ "${PARAM_STR}" != "" ]]; then
                        PARAM_STR="${PARAM_STR}, "
                    fi
                    PARAM_STR="${PARAM_STR}proto_scale=${PS}"
                fi

                echo "参数：${PARAM_STR}"
                echo "时间：$(date +'%Y-%m-%d %H:%M:%S')"
                echo "========================================"

                # 生成临时配置文件
                TEMP_CONFIG=$(generate_temp_config "${CANCER}" "${PW}" "${PCW}" "${PS}")
                if [ $? -ne 0 ]; then
                    echo "❌ 生成配置文件失败，跳过"
                    continue
                fi

                echo "✅ 临时配置：${TEMP_CONFIG}"

                # 自动选择 GPU
                GPU_ID=$(select_best_gpu)
                if [ -z "${GPU_ID}" ]; then
                    echo "❌ 无可用GPU，跳过"
                    continue
                fi

                echo "✅ 选中GPU：${GPU_ID}"

                # 日志文件名
                PW_LOG="${PW}"
                PCW_LOG="${PCW}"
                PS_LOG="${PS}"

                LOG_FILE="${LOG_DIR}/${MODEL}_${CANCER}_pw${PW_LOG}_pcw${PCW_LOG}_ps${PS_LOG}_GPU${GPU_ID}_$(date +'%Y%m%d_%H%M%S').log"

                echo "🚀 启动训练，日志：${LOG_FILE}"

                CUSTOM_CONFIG="${TEMP_CONFIG}" nohup python main.py \
                    --gpu "${GPU_ID}" \
                    --cancer "${CANCER}" \
                    --model_name "${MODEL}" > "${LOG_FILE}" 2>&1 &

                PID=$!
                PIDS+=("${PID}")
                RUNNING_TASKS=${#PIDS[@]}
                TOTAL_SUBMITTED=$((TOTAL_SUBMITTED + 1))

                echo "✅ 启动成功，PID：${PID}"
                echo "📄 日志：${LOG_FILE}"
                echo "当前运行任务数：${RUNNING_TASKS}/${MAX_PARALLEL_TASKS}"
                echo "已提交任务数：${TOTAL_SUBMITTED}/${TOTAL_EXP}"
                echo ""

                sleep "${START_DELAY}"

                # 启动后刷新一次，避免短任务已经结束但状态没更新
                refresh_running_pids

            done
        done
    done
done


# 等待剩余任务完成
if [ "${RUNNING_TASKS}" -gt 0 ]; then
    echo "========================================"
    echo "所有任务已提交，等待剩余 ${RUNNING_TASKS} 个任务完成..."
    echo "PIDs: ${PIDS[*]}"
    echo "等待开始时间：$(date +'%Y-%m-%d %H:%M:%S')"
    echo "========================================"

    for PID in "${PIDS[@]}"; do
        wait "${PID}" 2>/dev/null
        echo "✅ 任务 PID=${PID} 已完成"
    done

    PIDS=()
    RUNNING_TASKS=0

    echo "========================================"
    echo "✅ 所有剩余任务全部完成"
    echo "完成时间：$(date +'%Y-%m-%d %H:%M:%S')"
    echo "========================================"
fi


echo "========================================"
echo "🎉 所有多参数调优任务已全部完成！"
echo "📂 日志目录：${LOG_DIR}"
echo "🔍 查看运行：ps -ef | grep python | grep main.py"
echo "🎮 查看GPU：nvidia-smi"
echo "结束时间：$(date +'%Y-%m-%d %H:%M:%S')"
echo "========================================"

echo ""
echo "📊 实验完成后，使用以下命令提取结果："
echo "# 查看所有结果"
echo "grep \"Mean c-index:\" ${LOG_DIR}/*.log"
echo ""
echo "# 查看所有 proto_contrast_weight 相关结果"
echo "grep \"Mean c-index:\" ${LOG_DIR}/*pcw*"
echo ""
echo "# 查看特定组合结果"
echo "grep \"Mean c-index:\" ${LOG_DIR}/*pcw0.01*"