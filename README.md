# VisionLab — 交互式计算机视觉算法白盒实验室

一套面向工程展示与教学实测的 **Computer Vision Demo Gallery & White-Box Workbench**，涵盖 **9 大经典 + 现代深度学习 CV 应用**，采用 **React 19 + Vite + TypeScript + FastAPI + OpenCV + 纯 CPU ONNX Runtime + MediaPipe WASM** 前后端混合架构。

---

## 核心特色

- **全链路白盒可视化**：每个算法均通过统一 `PipelineContext` 自动捕获各阶段中间结果图与毫秒级分阶段耗时（Profiling）。
- **实时参数台 + 卷帘对比**：暴露 RANSAC 容差、FFT 频带半径、SSIM 灵敏度、Confidence/IoU 等核心参数，支持 Before/After 卷帘对比与交互画布操作（文档 4 角点拖拽、YOLO ROI 框选计数）。
- **所见即所跑的真实源码抽屉**：点击右上角「查看真实源码与原理」，直接实时读取当前执行的后端 Python 算法源码（或前端 TS 3D 姿态源码）与数学原理解读。
- **零 PyTorch 依赖极速部署**：深度学习模型全面标准化为轻量 `onnxruntime` CPU 推理（`yolov8n.onnx` 12.8MB + `u2netp.onnx` 4.5MB），无需 GPU 即可毫秒级出图；高帧率人脸 468 点与手势识别在浏览器端 `MediaPipe WASM/WebGL` 本地跑满 30~60 FPS。
- **开箱即演 + 支持踢馆**：内置 25 张精选实景与精密合成测试样图，支持随时上传自定义图片或开启摄像头实测。

---

## 9 大内置 CV 案例

| 分类 | Demo | 核心技术栈 | 互动亮点 |
| :--- | :--- | :--- | :--- |
| 几何与文档 | **智能文档与形状矫正** | Canny · DLT Homography · 光照除法 | 画布拖拽 4 角点实时重算单应矩阵与去阴影 |
| 几何与文档 | **特征匹配与全景拼接** | SIFT / Affine-SIFT / ORB · RANSAC · 羽化融合 | 绿/红内外点连线白盒可视化与重投影误差 |
| 频域与质检 | **翻拍识别与摩尔纹检测** | 2D Hann Window · 2D FFT · 带通 IFFT | 内置**实时摩尔纹注入器**，立竿见影验证频谱尖峰 |
| 频域与质检 | **工业视觉 AOI 缺陷质检** | ORB/ECC 对齐 · 光照归一化 · SSIM | 模拟旋转偏移 PCB / 金属法兰，输出 PASS/NG 与瑕疵明细 |
| 频域与质检 | **画质诊断与低照度增强** | Laplacian · Tenengrad · CLAHE · Retinex | 清晰度空间热力图 + 64-bin 亮度直方图演化 |
| 深度学习 | **实时目标检测与 ROI 计数** | YOLOv8n ONNX · 向量化 NMS · WebSocket | 单图白盒 + 摄像头实时流 + 鼠标框选 ROI 区域计数 |
| 深度学习 | **人脸 3D 姿态与手势追踪** | MediaPipe WASM/WebGL · SO(3) 欧拉角 | 60fps 端侧 468 点网格 + 鼻尖 3D 坐标轴 + 手势几何分类 |
| 深度学习 | **智能前景抠图与背景替换** | U²-Netp ONNX vs GrabCut · Alpha Matte | 深度学习与传统图割一键对比 + 真透明 PNG 导出 |
| 深度学习 | **光流场与运动轨迹分析** | Farneback 稠密光流 · Lucas-Kanade · WS | HSV 色轮方向场 / 矢量箭头 / 摄像头实时运动热力图 |

---

## 快速启动

### 1. 环境准备（首次运行）

```powershell
# 后端：使用 uv 创建 Python 3.12 环境、生成素材并下载轻量 ONNX 模型
cd backend
uv sync --python 3.12
uv run python scripts/prepare_assets.py
uv run python scripts/download_models.py

# 前端：安装依赖
cd ..\frontend
npm install
```

### 2. 开发模式一键启动

```powershell
.\scripts\dev.ps1
```
- 前端 Gallery 工作台：`http://127.0.0.1:5173`
- 后端 Swagger API 文档：`http://127.0.0.1:8000/docs`

### 3. 生产单进程模式（适合部署至服务器）

```powershell
.\scripts\build.ps1
cd backend
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```
打包完成后，FastAPI 会自动托管 `frontend/dist` 静态产物，**单端口单进程**即可完整对外提供服务。
