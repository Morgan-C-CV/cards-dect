# 实时扑克牌检测系统

基于YOLOv8的高效实时扑克牌检测系统，支持从摄像头或视频文件获取实时视频流，并智能识别扑克牌的花色和位置。

## 功能特点

### 🎯 核心功能
- **实时检测**: 支持摄像头和视频文件的实时扑克牌检测
- **高精度识别**: 识别52张标准扑克牌（A-K，四种花色）
- **位置定位**: 精确标注扑克牌在画面中的位置
- **花色分类**: 区分梅花(C)、方块(D)、红心(H)、黑桃(S)

### ⚡ 性能优化
- **关键帧提取**: 智能提取关键帧，减少不必要的计算
- **自适应策略**: 根据检测结果动态调整提取策略
- **多线程处理**: 支持异步检测，提高处理效率
- **结果缓存**: 缓存检测结果，避免重复计算
- **运动检测**: 基于背景减除的运动检测

### 🎮 交互功能
- **实时统计**: 显示FPS、处理比例、缓存命中率等性能指标
- **动态切换**: 运行时切换多线程模式和关键帧提取
- **帧保存**: 保存当前检测结果帧
- **视频录制**: 可选的输出视频保存功能

## 项目结构

```
realtime-cards-detection/
├── realtime_cards_detector.py    # 基础实时检测器
├── keyframe_extractor.py          # 关键帧提取模块
├── efficient_detector.py          # 高效检测器（推荐使用）
├── yolov8s_playing_cards.pt      # 预训练模型文件
├── data_config/                   # 配置文件目录
│   └── playing_cards.yaml        # 扑克牌类别配置
├── requirements.txt               # 依赖包列表
└── README.md                     # 项目说明文档
```

## 安装和配置

### 1. 环境要求
- Python 3.8+
- Ubuntu 18.04+ (推荐)
- 摄像头设备（可选）
- CUDA支持的GPU（可选，用于加速）

### 2. 安装依赖
```bash
# 进入项目目录
cd realtime-cards-detection

# 安装Python依赖
pip install -r requirements.txt

# 或者手动安装主要依赖
pip install ultralytics==8.0.0 opencv-python numpy
```

### 3. 验证安装
```bash
# 检查摄像头
python -c "import cv2; cap = cv2.VideoCapture(0); print('摄像头可用' if cap.isOpened() else '摄像头不可用'); cap.release()"

# 检查YOLO模型
python -c "from ultralytics import YOLO; print('YOLO可用')"
```

## 使用方法

### 基础使用

#### 1. 使用摄像头检测
```bash
# 使用默认摄像头
python efficient_detector.py

# 指定摄像头设备
python efficient_detector.py --source 0
```

#### 2. 使用视频文件检测
```bash
# 检测视频文件
python efficient_detector.py --source /path/to/video.mp4
```

#### 3. 保存检测结果
```bash
# 保存输出视频
python efficient_detector.py --save --output result.mp4
```

### 高级参数

```bash
python efficient_detector.py \
    --source 0 \
    --model yolov8s_playing_cards.pt \
    --confidence 0.6 \
    --save \
    --output detection_result.mp4
```

#### 参数说明
- `--source`: 视频源（0为默认摄像头，或视频文件路径）
- `--model`: YOLO模型文件路径
- `--confidence`: 检测置信度阈值（0.0-1.0）
- `--save`: 保存输出视频
- `--output`: 输出视频文件路径
- `--no-keyframe`: 禁用关键帧提取
- `--no-threading`: 禁用多线程处理

### 性能优化选项

#### 1. 禁用关键帧提取（提高检测频率）
```bash
python efficient_detector.py --no-keyframe
```

#### 2. 禁用多线程（降低CPU使用）
```bash
python efficient_detector.py --no-threading
```

#### 3. 调整置信度阈值
```bash
# 提高精度，减少误检
python efficient_detector.py --confidence 0.7

# 提高召回率，增加检测数量
python efficient_detector.py --confidence 0.3
```

## 交互控制

运行时按键控制：
- **'q'** - 退出程序
- **'s'** - 保存当前帧为图片
- **'r'** - 重置统计信息
- **'t'** - 切换多线程模式
- **'k'** - 切换关键帧提取模式

## 扑克牌识别说明

### 支持的扑克牌类型
系统可以识别标准52张扑克牌：

**数字牌**: 2, 3, 4, 5, 6, 7, 8, 9, 10
**人头牌**: J (Jack), Q (Queen), K (King), A (Ace)
**花色**: 
- C (Clubs, 梅花) - 黑色显示
- D (Diamonds, 方块) - 红色显示  
- H (Hearts, 红心) - 红色显示
- S (Spades, 黑桃) - 黑色显示

### 识别格式
扑克牌以"数字+花色"的格式显示，例如：
- `AC` = Ace of Clubs (梅花A)
- `10H` = 10 of Hearts (红心10)
- `KS` = King of Spades (黑桃K)

## 性能监控

### 实时显示指标
- **FPS**: 当前帧率
- **Processing**: 实际处理的帧比例
- **Keyframes**: 关键帧提取比例（如果启用）
- **Cache**: 缓存命中率

### 最终统计报告
程序结束时会显示完整的性能统计：
```
=== 性能统计 ===
运行时间: 60.5秒
总帧数: 1815
处理帧数: 363
处理比例: 20.0%
关键帧数: 363
关键帧比例: 20.0%
缓存命中: 1452
缓存命中率: 80.0%
平均FPS: 30.0
处理FPS: 6.0
```

## 技术架构

### 关键帧提取算法
1. **相似度检测**: 基于直方图和像素差异的帧相似度计算
2. **运动检测**: 使用背景减除算法检测场景变化
3. **质量评估**: 基于清晰度、对比度和熵的帧质量评分
4. **自适应策略**: 根据检测结果动态调整提取阈值

### 多线程架构
- **主线程**: 视频读取和结果显示
- **检测线程**: 异步执行YOLO推理
- **队列缓冲**: 使用队列实现线程间通信

### 缓存机制
- **结果缓存**: 缓存最近的检测结果
- **时间窗口**: 在指定时间窗口内复用结果
- **智能更新**: 基于场景变化智能更新缓存

## 故障排除

### 常见问题

#### 1. 摄像头无法打开
```bash
# 检查摄像头设备
ls /dev/video*

# 测试摄像头
python -c "import cv2; cap = cv2.VideoCapture(0); ret, frame = cap.read(); print('成功' if ret else '失败'); cap.release()"
```

#### 2. 模型文件不存在
确保`yolov8s_playing_cards.pt`文件在项目目录中：
```bash
ls -la yolov8s_playing_cards.pt
```

#### 3. 检测精度低
- 调整置信度阈值：`--confidence 0.3`
- 确保光照充足
- 保持扑克牌清晰可见
- 避免严重遮挡

#### 4. 性能问题
- 启用关键帧提取：移除`--no-keyframe`参数
- 启用多线程：移除`--no-threading`参数
- 降低输入分辨率
- 使用GPU加速（如果可用）

### 系统要求检查
```bash
# 检查Python版本
python --version

# 检查OpenCV版本
python -c "import cv2; print(cv2.__version__)"

# 检查PyTorch版本
python -c "import torch; print(torch.__version__)"

# 检查CUDA可用性
python -c "import torch; print('CUDA可用' if torch.cuda.is_available() else 'CUDA不可用')"
```

## 扩展开发

### 自定义检测器
```python
from efficient_detector import EfficientCardsDetector

# 创建自定义检测器
detector = EfficientCardsDetector(
    model_path="your_model.pt",
    confidence_threshold=0.6,
    use_keyframe_extraction=True,
    enable_threading=True
)

# 处理单帧
results = detector.get_detection_results(frame, time.time())
```

### 自定义关键帧提取
```python
from keyframe_extractor import AdaptiveKeyFrameExtractor

# 创建提取器
extractor = AdaptiveKeyFrameExtractor(
    similarity_threshold=0.8,
    min_interval=0.3,
    max_interval=2.0
)

# 提取关键帧
is_keyframe, keyframe, reason = extractor.extract_keyframe(frame)
```

## 许可证

本项目基于原始YOLOv8扑克牌检测项目开发，用于学习和研究目的。

## 贡献

欢迎提交Issue和Pull Request来改进这个项目！

## 更新日志

### v1.0.0
- 实现基础实时检测功能
- 添加关键帧提取优化
- 支持多线程处理
- 添加性能监控和统计
- 完善交互控制功能