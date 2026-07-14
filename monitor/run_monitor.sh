#!/bin/bash
# C-index 监控工具快捷启动脚本

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MONITOR_SCRIPT="${SCRIPT_DIR}/monitor_cindex.py"
LOG_DIR="${ROOT_DIR}/tuning_logs"

echo "=========================================="
echo "  C-index 监控工具"
echo "=========================================="
echo ""

# 检查 tuning_logs 文件夹是否存在
if [ ! -d "${LOG_DIR}" ]; then
    echo "❌ 错误: tuning_logs 文件夹不存在"
    exit 1
fi

# 统计日志文件数量
LOG_COUNT=$(ls "${LOG_DIR}"/*.log 2>/dev/null | wc -l)

if [ $LOG_COUNT -eq 0 ]; then
    echo "⚠️  警告: tuning_logs 文件夹中没有找到 .log 文件"
    exit 1
fi

echo "📊 发现 $LOG_COUNT 个日志文件"
echo ""

# 显示菜单
echo "请选择操作模式:"
echo "  1) 一次性生成所有图表 (推荐)"
echo "  2) 持续监控模式 (每30秒刷新)"
echo "  3) 自定义间隔监控"
echo ""
read -p "请输入选项 (1/2/3): " choice

case $choice in
    1)
        echo ""
        echo "🚀 正在生成所有图表..."
        python "${MONITOR_SCRIPT}" --once --log_dir "${LOG_DIR}"
        ;;
    2)
        echo ""
        echo "🔍 启动持续监控模式 (每30秒刷新)..."
        echo "按 Ctrl+C 停止监控"
        python "${MONITOR_SCRIPT}" --interval 30 --log_dir "${LOG_DIR}"
        ;;
    3)
        read -p "请输入刷新间隔(秒): " interval
        echo ""
        echo "🔍 启动持续监控模式 (每${interval}秒刷新)..."
        echo "按 Ctrl+C 停止监控"
        python "${MONITOR_SCRIPT}" --interval "$interval" --log_dir "${LOG_DIR}"
        ;;
    *)
        echo "❌ 无效选项"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "  完成!"
echo "=========================================="
