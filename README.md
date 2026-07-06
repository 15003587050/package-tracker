# 🎁 快递追踪系统 - 实时包裹检测

> 使用计算机视觉技术在仓库/快递站中快速找到指定的快递包裹。支持实时摄像头，无需GPU。

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Supervision](https://img.shields.io/badge/Built%20with-Supervision-purple)](https://github.com/roboflow/supervision)

## 🎯 功能特性

- ✅ **实时摄像头支持** - 无需上传视频，直接使用网络摄像头
- ✅ **CPU友好** - 在CPU上流畅运行（YOLOv8n达到15-20 FPS）
- ✅ **OCR文字识别** - 使用PaddleOCR自动读取包裹标签
- ✅ **模糊匹配** - 处理手写文字、倾斜角度、反光等情况
- ✅ **多目标追踪** - 使用ByteTrack跨帧追踪同一个包裹
- ✅ **实时可视化** - 匹配/未匹配包裹用不同颜色标注
- ✅ **异步处理** - 后台OCR线程保证视频流畅
- ✅ **完全本地化** - 无需依赖任何云API接口

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│               快递追踪系统                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                               │
│  主线程：视频捕获 + 检测 + 绘制（15-20 FPS）                │
│  ├─ OpenCV：从摄像头捕获帧                                   │
│  ├─ YOLO：检测画面中所有的包裹                               │
│  ├─ ByteTrack：追踪包裹的唯一ID                              │
│  └─ Supervision：标注和可视化结果                            │
│                                                               │
│  后台线程：文字识别（异步，不阻塞）                          │
│  ├─ PaddleOCR：从包裹区域提取文字                            │
│  ├─ 模糊匹配：比对提取的文字和目标快递号                     │
│  └─ 队列系统：非阻塞式结果传递                               │
│                                                               │
│  最终效果：无GPU也能15-20 FPS!                              │
│                                                               │
└─────────────────────────────────────────────────────────────────────────┘
```

## 📦 安装

### 1. 克隆仓库

```bash
git clone https://github.com/codegowin-gqj/package-tracker.git
cd package-tracker
```

### 2. 创建虚拟环境

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

## 🚀 快速开始

### 基本用法 - 实时摄像头

```bash
python main.py --target-id "10-1-2015" --camera 0
```

### 命令行参数

```bash
python main.py \
  --target-id "10-1-2015" \          # 要查找的快递号
  --camera 0 \                        # 摄像头设备ID（0=默认）
  --model "yolov8n.pt" \             # 检测模型
  --confidence 0.3 \                  # 检测置信度
  --match-threshold 0.65 \            # OCR匹配阈值
  --verbose                           # 显示调试信息
```

### 处理视频文件

```bash
python process_video.py \
  --input "warehouse.mp4" \
  --output "result.mp4" \
  --target-id "10-1-2015"
```

### 处理图像

```bash
python process_image.py \
  --input "package.jpg" \
  --output "result.jpg" \
  --target-id "10-1-2015"
```

## 📊 性能对比

### 检测速度（仅CPU）

| 模型 | 参数量 | 单帧推理时间 | 帧率 | 推荐度 |
|------|-------|-----------|------|--------|
| YOLOv8n | 3.2M | 50-100ms | 10-20 | ✅ **推荐** |
| YOLOv8s | 11.2M | 100-150ms | 7-10 | ✅ 良好 |
| YOLOv8m | 25.9M | 200-300ms | 3-5 | ❌ 太慢 |
| RF-DETR-nano | 较小 | 80-120ms | 8-12 | ✅ **备选** |

*测试环境：Intel i7-13700K CPU*

### 优化技术

| 优化策略 | 效果 |
|--------|------|
| **异步OCR线程** | 阻止OCR阻塞视频，FPS提升30% |
| **轻量级模型** | YOLOv8n在CPU上维持15-20 FPS |
| **分辨率缩放** | 1280x720 vs 1920x1080，快2-3倍 |
| **队列缓冲** | 处理高峰期不丢帧 |
| **增量跟踪** | ByteTrack保持包裹ID连贯性 |

## 💻 使用示例

### 示例1：实时查找包裹

```python
from src.tracker import RealtimePackageTracker

# 创建追踪器
tracker = RealtimePackageTracker(
    target_id="10-1-2015",
    camera_id=0,
    model_name="yolov8n.pt"
)

# 运行
tracker.run()

# 输出：
# ✅ 摄像头已打开
# 🔍 搜索目标: 10-1-2015
# FPS: 18.5 | Target: 10-1-2015
# 🎉 找到目标包裹! ID: 1
```

### 示例2：批量处理带结果

```python
from src.tracker import PackageTracker

tracker = PackageTracker(
    target_id="SF123456",
    model_path="yolov8s.pt"
)

# 处理图像
result_image, detections = tracker.process_image("warehouse.jpg")

for det in detections:
    if det['matched']:
        print(f"✓ 在此位置找到: {det['box']}")
        print(f"  识别文字: {det['recognized_text']}")
        print(f"  追踪ID: {det['tracker_id']}")
```

### 示例3：视频处理和告警

```python
from src.tracker import PackageTracker
import requests

tracker = PackageTracker(target_id="10-1-2015")

# 定义匹配时的回调函数
def on_match_found(tracker_id, text, frame):
    print(f"🎉 找到匹配! ID: {tracker_id}, 文字: {text}")
    # 发送邮件、企业微信、钉钉通知等
    # requests.post("https://webhook.site/xxx", json={"match": text})

tracker.on_match = on_match_found
tracker.process_video(
    input_path="warehouse.mp4",
    output_path="warehouse_tracked.mp4"
)
```

## ⚙️ 配置说明

创建 `config.yaml` 自定义设置：

```yaml
# 检测模型配置
detection:
  model: "yolov8n.pt"  # 模型选择: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
  device: "cpu"        # 计算设备: cpu, cuda, mps
  confidence: 0.3      # 检测置信度阈值 (0-1之间)
  iou_threshold: 0.5   # 非极大值抑制的IOU阈值

# OCR文字识别配置
ocr:
  use_gpu: false                    # 是否使用GPU加速OCR
  language: "ch"                    # 语言设置: ch (中文), en (英文)
  use_angle_cls: true               # 是否处理旋转文字
  enable_async: true                # 是否启用后台异步处理
  async_queue_size: 5               # 异步处理队列大小

# 目标追踪配置
tracking:
  min_hits: 3                       # 确认新追踪所需的最小连续帧数
  max_age: 30                       # 单个追踪丢失后最多保留的帧数
  iou_threshold: 0.3                # 追踪关联的IOU阈值
  track_buffer: 30                  # 追踪缓冲区大小

# 快递号匹配配置
matching:
  fuzzy_threshold: 0.65             # 模糊匹配阈值 (0-1，越低越容易匹配)
  allow_partial_match: true         # 是否允许部分字符串匹配
  preprocessing:
    remove_spaces: true             # 移除文字中的空格
    remove_special_chars: true      # 移除特殊字符
    lowercase: false                # 是否转为小写

# 摄像头配置
camera:
  device_id: 0                      # 摄像头设备ID
  width: 1280                       # 采集帧的宽度
  height: 720                       # 采集帧的高度
  fps: 30                          # 目标帧率
  flip_horizontal: false            # 是否水平翻转
  flip_vertical: false              # 是否竖直翻转
  autofocus: true                   # 是否启用自动对焦
  brightness: -1                    # 亮度调整 (-1 = 自动)
  contrast: -1                      # 对比度调整 (-1 = 自动)

# UI界面配置
ui:
  show_fps: true                    # 显示FPS计数器
  show_debug: false                 # 显示调试信息
  show_help: true                   # 显示键盘帮助提示
  font_scale: 0.8                   # 字体大小
  line_thickness: 2                 # 框线粗度
  
  # 颜色设置 (BGR格式)
  colors:
    matched: [0, 255, 0]            # 绿色 - 匹配
    unmatched: [128, 128, 128]      # 灰色 - 未匹配
    text_background: [200, 200, 200] # 浅灰 - 文字背景
    text_matched: [255, 255, 255]   # 白色 - 匹配文字
    text_unmatched: [0, 0, 0]       # 黑色 - 未匹配文字
  
  # 框样式
  matched_box_thickness: 4          # 匹配框粗度（加粗）
  unmatched_box_thickness: 1        # 未匹配框粗度（细线）

# 视频输出配置
video_output:
  codec: "mp4v"                     # 视频编码格式
  quality: 90                       # 视频质量 (1-100)
  save_frames: false                # 是否保存单帧图像

# 日志配置
logging:
  level: "INFO"                     # 日志级别: DEBUG, INFO, WARNING, ERROR
  file: "logs/package_tracker.log"  # 日志文件保存路径
  enable_file_logging: true         # 是否写入日志文件
  console_logging: true             # 是否输出到控制台

# 性能优化配置
performance:
  use_half_precision: false         # 是否使用FP16半精度 (仅GPU)
  max_workers: 2                    # 最大处理线程数
  batch_size: 1                     # 推理批处理大小
  cache_models: true                # 是否缓存已加载的模型

# 告警配置
alerts:
  enabled: false
  sound_enabled: false              # 找到目标时是否发出声音
  webhook_url: null                 # 找到时发送POST请求的URL
  email_enabled: false              # 是否启用邮件通知
  log_matches: true                 # 是否记录所有匹配事件
```

## 📁 项目结构

```
package-tracker/
├── main.py                    # CLI命令行入口（实时摄像头）
├── process_video.py          # 视频文件处理
├── process_image.py          # 图像文件处理
├── requirements.txt          # Python依赖
├── config.yaml              # 配置文件
├── README.md                # 本文件
├── .gitignore               # Git忽略文件
├── LICENSE                  # MIT许可证
│
├── src/
│   ├── __init__.py
│   └── tracker.py           # 主要的RealtimePackageTracker类
│
├── examples/
│   ├── basic_camera.py      # 简单摄像头示例
│   ├── video_processing.py  # 处理视频文件
│   ├── batch_processing.py  # 批量处理
│   ├── with_alerts.py       # 发送通知
│   └── custom_ui.py         # 自定义可视化
│
├── tests/
│   ├── test_tracker.py
│   ├── test_ocr.py
│   └── test_matcher.py
│
└── docker/
    ├── Dockerfile           # 容器镜像
    └── docker-compose.yml   # 多服务编排
```

## 🎨 可视化指南

**颜色编码：**
- 🟢 **绿色框**：找到的目标包裹
- ⚫ **灰色框**：其他包裹
- 📝 **文字标签**：识别出的快递号
- ✓ **勾号**：确认匹配
- ✗ **叉号**：无匹配

**信息显示：**
```
┌────────────────────────────────────────────────────────┐
│ FPS: 18.5 | 目标: 10-1-2015           │  (左上)
│                                        │
│  🟢 ✓ 10-1-2015                       │  (绿框 - 找到!)
│                                        │
│  ⚫ ✗ SF123456                        │  (灰框)
│  ⚫ ✗ YTO789012                       │  (灰框)
│                                        │
│ 按 'q' 退出, 'space' 暂停              │  (底部)
└────────────────────────────────────────────────────────┘
```

## 🐛 问题排查

### 摄像头无法打开
```bash
# 尝试不同的摄像头ID
python main.py --target-id "10-1-2015" --camera 1
python main.py --target-id "10-1-2015" --camera 2
```

### 性能低下（FPS低）
```bash
# 使用轻量级模型
python main.py --target-id "10-1-2015" --model "yolov8n.pt"

# 编辑 config.yaml 降低分辨率
# camera:
#   width: 640
#   height: 480
```

### OCR识别效果差
```bash
# 调整匹配阈值（更宽松的匹配）
python main.py --target-id "10-1-2015" --match-threshold 0.55
```

### 内存不足
```bash
# 禁用异步OCR或减小队列
# 编辑 config.yaml:
# ocr:
#   enable_async: false
#   async_queue_size: 2
```

## 🚀 高级功能

### 自定义检测模型

```python
from src.tracker import RealtimePackageTracker
from ultralytics import YOLO

# 使用自己训练的模型
custom_model = YOLO("path/to/your/model.pt")
tracker = RealtimePackageTracker(target_id="10-1-2015")
tracker.model = custom_model
tracker.run()
```

### 发送告警通知

```python
import requests
from src.tracker import RealtimePackageTracker
from datetime import datetime

tracker = RealtimePackageTracker(target_id="10-1-2015")

# 挂接到匹配事件
original_process = tracker.process_frame

def on_match(frame, matched_indices):
    if matched_indices:
        # 发送Slack消息
        requests.post("https://hooks.slack.com/xxx", json={
            "text": f"找到包裹: 10-1-2015 时间: {datetime.now()}"
        })

tracker.on_match_callback = on_match
tracker.run()
```

### 批量处理

```python
from pathlib import Path
from src.tracker import PackageTracker

tracker = PackageTracker(target_id="10-1-2015")

for video_file in Path("videos").glob("*.mp4"):
    print(f"处理: {video_file}...")
    tracker.process_video(
        str(video_file),
        str(video_file).replace(".mp4", "_tracked.mp4")
    )
```

## 📋 支持的格式

**输入：**
- 视频：`.mp4`, `.avi`, `.mov`, `.mkv`
- 图像：`.jpg`, `.png`, `.bmp`
- 摄像头：USB摄像头、内置摄像头、IP摄像头(RTSP)

**输出：**
- 视频：`.mp4` (H.264编码)
- 图像：`.jpg`, `.png`
- 日志：`.csv`, `.json`

## 🤝 贡献指南

欢迎提交贡献！请按以下步骤：

1. Fork本仓库
2. 创建功能分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m '添加了某个功能'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 开启Pull Request

## 📄 许可证

MIT License - 详见 LICENSE 文件

## 🙏 致谢

- 基于 [Supervision](https://github.com/roboflow/supervision) - 计算机视觉工具库
- 检测模型：[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- 文字识别：[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- 目标追踪：[ByteTrack](https://github.com/ifzhang/ByteTrack)

## 📞 支持

如有问题、建议或疑问：
- 提交 [Issue](https://github.com/15003587050/package-tracker/issues)
- 发起 [Discussion](https://github.com/15003587050/package-tracker/discussions)
- 查看 [文档](./docs)

## 🗺️ 项目路线图

- [ ] Web UI (Flask/React)
- [ ] Docker容器支持
- [ ] 多摄像头支持
- [ ] 数据库集成 (SQLite)
- [ ] REST API接口
- [ ] 移动应用 (Flutter)
- [ ] GPU加速 (CUDA/TensorRT)
- [ ] 模型训练指南
- [ ] 语音告警
- [ ] 邮件/短信通知

---

**用❤️打造，为快递员和电商从业者而生**
