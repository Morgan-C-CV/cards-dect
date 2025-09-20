#!/bin/bash

# 实时扑克牌检测系统启动脚本
# 适用于Ubuntu系统

set -e  # 遇到错误时退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的消息
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查Python版本
check_python() {
    print_info "检查Python版本..."
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
        print_success "Python版本: $PYTHON_VERSION"
        PYTHON_CMD="python3"
    elif command -v python &> /dev/null; then
        PYTHON_VERSION=$(python --version 2>&1 | cut -d' ' -f2)
        print_success "Python版本: $PYTHON_VERSION"
        PYTHON_CMD="python"
    else
        print_error "未找到Python，请先安装Python 3.8+"
        exit 1
    fi
}

# 检查依赖包
check_dependencies() {
    print_info "检查依赖包..."
    
    if [ -f "requirements.txt" ]; then
        print_info "发现requirements.txt，检查依赖包安装状态..."
        
        # 检查主要依赖
        MISSING_DEPS=()
        
        if ! $PYTHON_CMD -c "import cv2" &> /dev/null; then
            MISSING_DEPS+=("opencv-python")
        fi
        
        if ! $PYTHON_CMD -c "import numpy" &> /dev/null; then
            MISSING_DEPS+=("numpy")
        fi
        
        if ! $PYTHON_CMD -c "from ultralytics import YOLO" &> /dev/null; then
            MISSING_DEPS+=("ultralytics")
        fi
        
        if [ ${#MISSING_DEPS[@]} -gt 0 ]; then
            print_warning "缺少依赖包: ${MISSING_DEPS[*]}"
            read -p "是否自动安装缺少的依赖包？(y/n): " -n 1 -r
            echo
            if [[ $REPLY =~ ^[Yy]$ ]]; then
                print_info "安装依赖包..."
                $PYTHON_CMD -m pip install -r requirements.txt
                print_success "依赖包安装完成"
            else
                print_error "请手动安装依赖包: pip install -r requirements.txt"
                exit 1
            fi
        else
            print_success "所有依赖包已安装"
        fi
    else
        print_warning "未找到requirements.txt文件"
    fi
}

# 检查模型文件
check_model() {
    print_info "检查模型文件..."
    
    if [ -f "yolov8s_playing_cards.pt" ]; then
        MODEL_SIZE=$(du -h "yolov8s_playing_cards.pt" | cut -f1)
        print_success "模型文件存在: yolov8s_playing_cards.pt ($MODEL_SIZE)"
    else
        print_error "模型文件不存在: yolov8s_playing_cards.pt"
        print_info "请确保模型文件在当前目录中"
        exit 1
    fi
}

# 检查摄像头
check_camera() {
    print_info "检查摄像头设备..."
    
    if ls /dev/video* &> /dev/null; then
        CAMERAS=$(ls /dev/video* | wc -l)
        print_success "发现 $CAMERAS 个摄像头设备"
        ls /dev/video* | while read camera; do
            print_info "  - $camera"
        done
    else
        print_warning "未发现摄像头设备"
        print_info "您仍然可以使用视频文件进行检测"
    fi
}

# 运行系统测试
run_test() {
    print_info "运行系统测试..."
    
    if [ -f "test_system.py" ]; then
        $PYTHON_CMD test_system.py
    else
        print_warning "测试脚本不存在，跳过测试"
    fi
}

# 显示使用说明
show_usage() {
    echo
    print_info "=== 使用说明 ==="
    echo "1. 摄像头检测:"
    echo "   $PYTHON_CMD efficient_detector.py"
    echo
    echo "2. 视频文件检测:"
    echo "   $PYTHON_CMD efficient_detector.py --source /path/to/video.mp4"
    echo
    echo "3. 保存检测结果:"
    echo "   $PYTHON_CMD efficient_detector.py --save --output result.mp4"
    echo
    echo "4. 调整检测参数:"
    echo "   $PYTHON_CMD efficient_detector.py --confidence 0.6 --no-keyframe"
    echo
    echo "5. 运行时控制:"
    echo "   - 'q': 退出程序"
    echo "   - 's': 保存当前帧"
    echo "   - 'r': 重置统计"
    echo "   - 't': 切换多线程模式"
    echo "   - 'k': 切换关键帧提取"
    echo
}

# 主菜单
show_menu() {
    echo
    print_info "=== 实时扑克牌检测系统 ==="
    echo "请选择操作:"
    echo "1) 使用默认摄像头开始检测"
    echo "2) 选择视频文件进行检测"
    echo "3) 运行系统测试"
    echo "4) 显示使用说明"
    echo "5) 退出"
    echo
    read -p "请输入选项 (1-5): " choice
    
    case $choice in
        1)
            print_info "启动摄像头检测..."
            $PYTHON_CMD efficient_detector.py
            ;;
        2)
            read -p "请输入视频文件路径: " video_path
            if [ -f "$video_path" ]; then
                print_info "启动视频文件检测..."
                $PYTHON_CMD efficient_detector.py --source "$video_path"
            else
                print_error "视频文件不存在: $video_path"
            fi
            ;;
        3)
            run_test
            ;;
        4)
            show_usage
            show_menu
            ;;
        5)
            print_info "退出程序"
            exit 0
            ;;
        *)
            print_error "无效选项，请重新选择"
            show_menu
            ;;
    esac
}

# 主函数
main() {
    echo "======================================"
    echo "    实时扑克牌检测系统启动脚本"
    echo "======================================"
    echo
    
    # 检查系统环境
    check_python
    check_dependencies
    check_model
    check_camera
    
    print_success "系统检查完成！"
    
    # 显示主菜单
    show_menu
}

# 捕获Ctrl+C信号
trap 'print_info "\n程序被用户中断"; exit 0' INT

# 运行主函数
main "$@"