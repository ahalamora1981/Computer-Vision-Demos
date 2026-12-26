# VisionLab — 交互式计算机视觉算法白盒实验室（SPEC）

> **项目代号**：VisionLab (`Computer-Vision-Demos`)  
> **文档定位**：本规范作为后续全部前后端代码、算法模块、素材脚本与测试验收的唯一工程基准。  
> **目标受众与核心价值**：打造一套兼具**经典计算机视觉底层深度**、**现代端侧/ONNX 深度学习推理能力**与**工业级工程化质感**的交互式 CV Demo Gallery，直观展示 AI Coding 在复杂视觉算法研发与全栈落地上的真实水准。

---

## 1. 设计理念与核心卖点（White-Box First）

为了彻底区别于“调包侠玩具页面”，本系统遵循四大工程原则：

1. **全链路白盒可视化（Pipeline Inspector）**
   每个后端算法均基于统一的白盒流水线基类运行，不仅输出最终结果，还自动捕获并展示每一个中间阶段产物（如滤波、梯度、边缘、频谱、内外点连线、差分掩码）及其精确毫秒耗时。
2. **实时交互与参数实验室（Live Parameter Playground）**
   暴露关键算法超参（RANSAC 阈值、FFT 频带掩码、SSIM 敏感度、Confidence/IoU、角点坐标、ROI 计数多边形等），支持滑块/画布实时交互重算、卷帘式 Before/After 对比、数值指标监控。
3. **开箱即演 + 现场“踢馆”模式（Zero-Friction + Bring Your Own Input）**
   每个 Demo 均内置多组精心挑选/精准合成的基准样图，打开即演；同时支持随时上传任意自定义图片，支持摄像头实时画面实测。
4. **所见即所跑的真实源码透视（Live Source Inspector）**
   前端每个工作台内置“源码与原理”抽屉，**直接读取项目内真实运行的后端 Python 算法源码（或前端 TS/WASM 源码）**与数学原理说明，算法层与 Web 路由彻底解耦，代码整洁可单测、可直接复用到生产服务。

---

## 2. 系统架构与技术栈

### 2.1 整体架构

```mermaid
flowchart LR
    subgraph Browser["前端工作台 (React 19 + Vite + TypeScript + Tailwind)"]
        UI["Gallery 大厅 & 统一白盒工作台"]
        Canvas["交互画布 (拖拽角点 / 卷帘对比 / ROI绘制 / 叠绘)"]
        EdgeCV["浏览器端侧视觉 (MediaPipe WASM / WebGL)\n人脸 468 点 3D 姿态 & 手势追踪 (30-60 FPS)"]
    end

    subgraph Backend["Python 算法服务 (uv + Python 3.12 + FastAPI)"]
        API["REST API + Swagger (/docs) + WebSocket"]
        Pipeline["白盒 Pipeline 引擎 (步骤捕获 + 耗时 Profiling)"]
        ClassicCV["经典 CV 引擎\nOpenCV / NumPy / SciPy / scikit-image"]
        OnnxCV["轻量深度学习引擎\nONNX Runtime (CPU, 无 PyTorch 依赖)"]
        SourceAPI["真实源码读取服务 (安全白名单映射)"]
    end

    subgraph Storage["本地资产与缓存"]
        Assets["内置样图库 (公开真实素材 + 合成基准图)"]
        Models["轻量 ONNX 模型缓存 (~15-30MB)"]
    end

    UI <-->|"HTTP REST (JSON + Base64/Multipart)"| API
    Canvas <-->|"WebSocket (YOLO / 光流实时流)"| API
    UI <--> EdgeCV
    API --> Pipeline
    Pipeline --> ClassicCV
    Pipeline --> OnnxCV
    API --> SourceAPI
    ClassicCV --> Assets
    OnnxCV --> Models
```

### 2.2 技术栈选型（适配本机与未来服务器部署）

| 层级 | 技术选型 | 选型理由 |
| :--- | :--- | :--- |
| **Python 环境管理** | `uv` (已检测 v0.10.9) + **Python 3.12** | 避开 Python 3.14 生态 wheel 缺失风险；`pyproject.toml` + `uv.lock` 保证服务器部署一键复现 |
| **后端 Web 框架** | **FastAPI + Uvicorn + Pydantic v2** | 高性能异步、强类型参数校验、自动生成 `/docs` Swagger 接口文档、原生支持 WebSocket |
| **经典 CV 栈** | `opencv-python-headless`, `numpy`, `scipy`, `scikit-image`, `pillow` | 工业标准数值与图像处理栈，`headless` 版避免服务器无 GUI 依赖冲突 |
| **深度学习推理** | **`onnxruntime`** (纯 CPU) | 彻底脱离数 GB 的 PyTorch 依赖，毫秒级 CPU 推理，极小部署体积，符合生产推理规范 |
| **前端框架** | **React 19 + TypeScript + Vite** (Node v24 / npm 11) | 极速热更新；打包后为纯静态 `dist/`，生产环境可由 FastAPI 单进程直接托管 |
| **前端 UI 与画布** | **Tailwind CSS + Lucide Icons + 原生 Canvas 2D / SVG** | 精准控制像素级交互（角点拖拽、ROI 区域、卷帘对比、频谱与直方图绘制），无笨重 UI 框架限制 |
| **端侧实时互动** | **`@mediapipe/tasks-vision`** (WASM / WebGL) | 人脸网格与手势追踪在浏览器本地跑满 30~60 FPS，零网络延迟，上云不消耗服务器算力 |

### 2.3 本地开发与服务器部署模式

- **本地开发模式**：Vite (`localhost:5173`) 开启 `/api` 与 `/ws` 代理至 FastAPI (`localhost:8000`)，前后端双热重载，通过 `scripts/dev.ps1` 一键启动。
- **生产部署模式**：执行 `npm run build` 生成 `frontend/dist`；FastAPI 检测到 `frontend/dist` 存在时自动挂载静态资源及 SPA 回退路由，**单进程单端口**对外提供完整服务（并预留 `Dockerfile` 方案方便后续容器化部署）。

---

## 3. 九大核心 CV Demo 详细规格

按三大能力矩阵组织，共 **9 个独立可交互 Demo**：

### 模块 A：经典几何与文档视觉

#### 1. 智能文档 / 形状透视矫正 (`document-rectify`)
- **运行通道**：Backend REST (`POST /api/demos/document-rectify/run`)
- **技术标签**：`Homography` `Canny` `Contour Approximation` `Shadow Removal`
- **白盒处理流水线**：
  1. `preprocess`：等比缩放工作图 + 高斯滤波降噪。
  2. `edges`：自适应 Canny 边缘检测 + 形态学闭运算连接断边。
  3. `quad_detect`：轮廓提取与多边形逼近（`approxPolyDP`），筛选最大面积凸四边形；若未命中则自动启用最小外接矩形/霍夫边界交点退避策略，输出有序四角点 `[TL, TR, BR, BL]`。
  4. `rectify`：根据目标宽高比求解 $3\times 3$ 单应性矩阵 $H$（`getPerspectiveTransform`），执行双三次透视变换（`warpPerspective`）。
  5. `enhance`：可选扫描件增强——采用大核闭运算估计背景光照面，通过光照除法消除不均匀阴影，并支持“彩色去阴影 / 锐利黑白扫描件（自适应阈值）”切换。
- **核心交互与可调参数**：
  - **画布 4 角点自由拖拽微调**：后端返回自动检测角点坐标（归一化 `[0,1]`），用户可在前端原图画布上直接拖拽任意角点，松手自动携带 `manual_corners` 重算透视矫正。
  - 参数：`canny_low` (20-150, 默认 50)、`canny_high` (80-250, 默认 150)、`enhance_mode` (`none` | `de_shadow` | `scan_bw`)、`auto_crop_margin` (0-20px)。
- **输出指标**：检测到的四角点坐标、估算文档宽高比、完整 $3\times 3$ 单应性矩阵 $H$、分阶段耗时。

#### 2. 特征匹配与全景图像拼接 (`feature-stitch`)
- **运行通道**：Backend REST（双图输入：`image` + `image2`）
- **技术标签**：`SIFT / ORB / AKAZE` `Lowe's Ratio` `RANSAC` `Feather Blending`
- **白盒处理流水线**：
  1. `keypoints`：左右双图分别提取关键点与描述子，可视化特征点分布。
  2. `raw_matches`：KNN 特征匹配 + Lowe's Ratio Test 过滤歧义匹配。
  3. `ransac_inliers`：RANSAC 鲁棒估计单应矩阵，绘制**绿色内点连线（Inliers）vs 红色外点连线（Outliers）**对比图。
  4. `warp_blend`：将右图投影到左图坐标系，重叠区域执行线性距离权重羽化融合（Feather Blending），消除硬拼接缝并自动裁剪黑边。
- **可调参数**：`detector` (`SIFT` | `AKAZE` | `ORB`)、`ratio_thresh` (0.50-0.90, 默认 0.75)、`ransac_reproj_thresh` (1.0-10.0px, 默认 4.0)、`blend_mode` (`feather` | `overlay`)。
- **输出指标**：左右特征点数、Ratio Test 通过数、RANSAC 内点数 & 内点率（%）、平均重投影误差（px）、$3\times 3$ 单应矩阵。

---

### 模块 B：频域信号分析、防伪与工业质检

#### 3. 翻拍识别与摩尔纹频谱检测 (`moire-detect`)
- **运行通道**：Backend REST
- **技术标签**：`2D FFT` `Hann Window` `Spectral Peak` `Anti-Spoofing`
- **白盒处理流水线**：
  1. `windowed_gray`：灰度化 + 乘以二维汉宁窗（2D Hann Window），抑制图像边界截断引起的十字频谱泄漏。
  2. `fft_spectrum`：2D FFT + `fftshift` 中心化，计算对数幅值谱 $\log(1 + |F(u,v)|)$ 并映射为科研伪彩色（Inferno/Turbo）频谱图，叠加高频检测环带与异常周期峰标注圆圈。
  3. `peak_analysis`：在排除低频直流（DC）与水平/垂直轴向泄露带后的中高频环带内，通过局部极大值与背景中值滤波对比（SNR 显著性检验）定位周期性尖峰，结合高频能量占比与局部色散方差（RGB 通道高频残差）计算综合翻拍风险分（0~100）。
  4. `spatial_heatmap`：基于带通逆傅里叶变换（Band-pass IFFT）反演空间域摩尔纹能量分布，叠加生成**摩尔纹空间热力图**。
- **核心交互（演示彩蛋）**：
  - **实时摩尔纹注入器（Moiré Simulator）**：参数面板提供 `simulate_moire` 开关，开启后可在任意正常照片上实时合成可控频率、角度、强度的屏幕栅格干涉摩尔纹，直观演示“原图无峰 → 注入摩尔纹 → FFT 频谱对称尖峰暴起 → 翻拍风险报警”的完整因果链。
  - 参数：`simulate_moire` (bool)、`sim_frequency` (0.08-0.35)、`sim_angle` (0-180°)、`sim_strength` (0.1-0.6)、`inner_radius_ratio` (0.08-0.30)、`peak_snr_thresh` (2.0-6.0)。
- **输出指标**：翻拍判定（`正常实拍` / `疑似翻拍` / `高度疑似翻拍`）、风险评分（0-100）、显著频谱尖峰数量、主峰频率与角度、高频带能量占比。

#### 4. 工业视觉模板对齐与缺陷检测 (`defect-inspect`)
- **运行通道**：Backend REST（双图输入：`image` 标准良品模板 + `image2` 待测样本）
- **技术标签**：`Template Alignment` `SSIM` `Morphology` `AOI QC`
- **白盒处理流水线**：
  1. `alignment`：对待测图与模板图执行特征对齐（ORB + RANSAC 单应配准，可选开启 ECC 亚像素微调），消除产线传送带上的旋转与位移偏差，输出对齐误差与叠合预览。
  2. `illumination_norm`：基于有效重叠区域执行均值-标准差光照归一化，屏蔽环境光波动。
  3. `diff_ssim`：融合结构相似性误差图（$1 - \text{SSIM}$）与加权绝对差分，输出缺陷热力图。
  4. `defect_mask`：自适应阈值分割 + 形态学开/闭运算去噪 + 最小面积过滤。
  5. `qc_report`：提取每个缺陷连通域，标注编号、红色边界框、缺陷轮廓、像素面积与占比，给出产线 **PASS / NG** 结论。
- **可调参数**：`align_method` (`homography` | `homography_ecc` | `none`)、`sensitivity` (0.1-1.0)、`min_defect_area` (10-1000 px²)、`morph_kernel` (3/5/7)、`ng_area_threshold` (总缺陷面积阈值)。
- **输出指标**：质检结论（`PASS` / `NG`）、对齐偏移量（位移 px & 旋转角度°）、全局 SSIM 相似度、缺陷数量、缺陷明细表（ID、位置、面积、外接框）。

#### 5. 图像清晰度诊断与低照度增强 (`quality-enhance`)
- **运行通道**：Backend REST
- **技术标签**：`Laplacian Variance` `Tenengrad` `CLAHE` `MSRCR Retinex`
- **白盒处理流水线**：
  1. `sharpness_map`：分块计算局部拉普拉斯方差与 Tenengrad 梯度，生成空间清晰度热力图（高亮对焦清晰区 vs 模糊区）。
  2. `exposure_diag`：计算亮度均值、动态范围、过曝/欠曝像素占比与 256 级亮度/RGB 直方图数据。
  3. `enhancement`：支持自由切换与组合增强算法——**LAB 空间 CLAHE 自适应均衡**、**多尺度 Retinex 风格光照恢复**、**自适应 Gamma 校正**、**Unsharp Mask 锐化**。
  4. `post_analysis`：输出增强后的直方图与清晰度/对比度提升百分比。
- **可调参数**：`method` (`clahe` | `retinex` | `gamma` | `auto_combo`)、`clahe_clip` (1.0-8.0)、`gamma` (0.3-2.5)、`sharpen_amount` (0.0-2.0)。
- **输出指标**：清晰度综合评级（清晰/轻微模糊/严重失焦）、Laplacian 方差、Tenengrad 得分、FFT 高频占比、增强前后直方图 JSON（前端渲染精致对比曲线）。

---

### 模块 C：现代深度学习推理与实时互动

#### 6. 实时目标检测与 ROI 区域计数 (`yolo-detect`)
- **运行通道**：单图 Backend REST + 摄像头实时流 Backend WebSocket (`/ws/yolo`)
- **技术标签**：`YOLOv8n ONNX` `CPU Inference` `Vectorized NMS` `ROI Counter`
- **算法与白盒亮点**：
  - **纯 `onnxruntime` + NumPy 实现完整推理链路**：Letterbox 等比填充 → BGR2RGB & NCHW 归一化 → ONNX Session 推理 → 纯 NumPy 向量化坐标反算与类别感知 NMS（完全不引入 PyTorch/Ultralytics 运行时，源码极度干净透明）。
  - 白盒步骤展示：`Letterbox 预处理视图` → `NMS 前原始候选框热图` → `NMS 过滤后最终检测框与 ROI 统计`。
- **核心交互与可调参数**：
  - 支持**静态图分析**与**摄像头实时检测**一键切换。
  - **交互式 ROI 区域计数**：用户可在画布上开启/拖拽调整多边形或矩形关注区（ROI），实时统计落入该区域内的目标数量与类别分布。
  - 参数：`conf_thresh` (0.10-0.90, 默认 0.35)、`iou_thresh` (0.10-0.85, 默认 0.45)、`class_filter`（多选常见 COCO 类别，默认全部）、`roi_box`（归一化区域坐标）。
- **输出指标**：检测目标总数、ROI 内目标数、按类别计数分布、推理拆解耗时（预处理 ms / ONNX 推理 ms / NMS 后处理 ms）、实时 FPS。

#### 7. 实时人脸 3D 姿态与手势追踪 (`face-hand-3d`)
- **运行通道**：浏览器端侧 **MediaPipe Tasks Vision (WASM / WebGL)**，纯前端零延迟（30~60 FPS），支持摄像头与上传图片
- **技术标签**：`MediaPipe WASM` `468 Face Mesh` `3D Head Pose` `21-pt Hand Tracking`
- **双模式实时分析**：
  - **模式 A：人脸 468 关键点与 3D 头部姿态**
    - 实时绘制 468 点人脸网格、虹膜轮廓与嘴唇/眼部关键点。
    - 基于 MediaPipe 输出的 4×4 面部变换矩阵（Facial Transformation Matrix）实时解算欧拉角 **Pitch（俯仰）/ Yaw（偏航）/ Roll（滚转）**，并在鼻尖绘制实时 3D 空间坐标轴（RGB 对应 XYZ）。
    - 计算左右眼 **EAR（Eye Aspect Ratio）** 与嘴部张合比 **MAR**，实现实时眨眼计数与简单疲劳/注意力状态提示。
  - **模式 B：双手 21 关键点骨架与手势识别**
    - 实时渲染双手骨骼连线与关节点，基于几何向量夹角实时计算各指弯曲角度与拇指-食指捏合距离。
    - 规则引擎实时判别常见手势（Open Palm / Fist / Victory / Thumbs Up / Pointing / OK / Pinch），并支持在画布上“指尖捏合虚拟画笔/指示器”彩蛋交互。
- **源码展示**：前端通过 Vite `?raw` 导入真实的姿态解算与手势几何引擎 TypeScript 源码供抽屉查看。

#### 8. 智能前景抠图与背景替换 (`smart-matting`)
- **运行通道**：Backend REST
- **技术标签**：`U²-Netp ONNX` `Alpha Matte` `GrabCut Compare` `Background Bokeh`
- **白盒处理流水线**：
  1. `salient_infer`：轻量级 `u2netp.onnx` (~4.7MB) 纯 CPU 前向推理，输出显著性前景概率图。
  2. `alpha_refine`：对 Alpha Matte 执行阈值塑形、边缘形态学微调（膨胀/腐蚀）与高斯羽化，可选支持与经典 **OpenCV GrabCut** 结果对比，直观展现深度学习与传统图割的效果/速度差异。
  3. `compose`：按选定模式合成最终图像（透明 PNG 棋盘格 / 纯色证件照蓝白红底 / 原背景高斯大光圈虚化 / 预设风景图替换）。
- **可调参数**：`engine` (`u2netp_onnx` | `grabcut_classic`)、`bg_mode` (`transparent` | `blur` | `solid_blue` | `solid_white` | `custom_bg`)、`blur_strength` (5-61)、`edge_feather` (0-15)、`alpha_threshold` (0.0-1.0)。
- **输出能力**：支持一键下载带透明通道的真 PNG 文件；展示原始概率图、精修 Alpha Matte 与合成终图。

#### 9. 实时光流场与运动轨迹分析 (`optical-flow`)
- **运行通道**：摄像头实时流 Backend WebSocket (`/ws/optical-flow`) + 双帧静态样本/合成运动序列 Backend REST
- **技术标签**：`Farneback Dense Flow` `Lucas-Kanade Sparse` `HSV Color Wheel` `Motion Heatmap`
- **双模式白盒算法**：
  - **稠密光流（Farneback）**：计算逐像素速度场 $(u, v)$，转化为极坐标（幅值与方向），以 **HSV 色轮编码**渲染彩色运动场，并支持叠加采样网格矢量箭头。
  - **稀疏光流（Lucas-Kanade）**：Shi-Tomasi 角点检测 + 金字塔光流追踪，绘制动态彩色运动轨迹拖尾。
- **可调参数**：`mode` (`dense_hsv` | `dense_arrows` | `sparse_tracks` | `motion_heatmap`)、`pyr_scale`、`winsize` (9-31)、`motion_gain` (幅值增益放大系数)。
- **输出指标**：平均运动幅值、主运动方向角、高动态像素占比（运动活跃度 %）、追踪特征点存活数、实时 FPS。

---

## 4. 素材与模型准备策略

### 4.1 样图资产（`backend/app/assets/samples/`）
通过可复现脚本 `backend/scripts/prepare_assets.py` 自动化构建，优先网络拉取免版权真实图像，程序合成补齐精密基准样本：

| Demo | 真实场景样图来源（优先网络获取，开源/CC0） | 程序化精密合成样本（必选） |
| :--- | :--- | :--- |
| `document-rectify` | 倾斜拍摄的书籍/杂志/名片/标牌照片 | 逼真倾斜 A4 合同/技术规格页（含透视畸变 + 渐变光照阴影 + 纸张噪点） |
| `feature-stitch` | OpenCV 官方 / Wikimedia 开源左右重叠全景建筑/风景照（2 组） | 带已知真实单应变换的重叠棋盘/城市纹理双图（可验证理论误差） |
| `moire-detect` | 清晰建筑/人像/文字图（作为真实基准） | 多组高精度模拟屏幕翻拍图（RGB 子像素栅格 + 干涉条纹摩尔纹） |
| `defect-inspect` | — | **2 套高仿真工业样件**：① PCB 电路板（标准版 + 含划痕/断线/焊盘缺失+轻微旋转偏移版）；② 精密工业仪表盘/金属件（标准版 + 缺口/污渍版） |
| `quality-enhance` | 真实低照度夜景/背光风景照 | 清晰基准图 + 人工失焦/运动模糊对比组 |
| `yolo-detect` | 真实街景（车辆+行人+红绿灯）、室内桌面物体图（OpenCV / COCO 公开样例） | — |
| `face-hand-3d` | 真实清晰正面人像照 & 手势图（供无摄像头或静态测试用） | — |
| `smart-matting` | 真实人像照、动物/产品静物照 + 1 张替换用风景背景图 | — |
| `optical-flow` | — | 高纹理运动双帧序列（旋转齿轮 + 平移物体合成帧，确保静态演示也能一键出华丽光流场） |

> **兜底机制**：若某些外部图片 URL 在当前网络环境下载失败，脚本将自动尝试备用源或调用本地高质量合成生成器补齐，保证首次启动零破图。

### 4.2 轻量级 ONNX 模型（`backend/models/`）
由 `backend/scripts/download_models.py` 负责下载校验，同时在推理类首次调用时支持自动懒加载下载：
- `yolov8n.onnx` (~12.2 MB) — COCO 80 类目标检测，公开直链下载（优先 GitHub Release / HuggingFace 镜像）。
- `u2netp.onnx` (~4.7 MB) — 轻量级通用前景分割模型，CPU 推理约 60~150ms。
- MediaPipe 模型（`face_landmarker.task`、`hand_landmarker.task`）：前端按需从官方 CDN 加载，如部署至内网也支持放置于 `frontend/public/models/`。

---

## 5. API 接口契约规范

### 5.1 REST 端点

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/api/health` | 返回后端运行状态、Python / OpenCV / ONNXRuntime 版本、CPU 核心数、模型就绪清单 |
| `GET` | `/api/demos` | 返回全部 9 个 Demo 的元数据（ID、分类、标题、摘要、标签、支持输入方式、参数 Schema、内置样图清单） |
| `GET` | `/api/samples/{demo_id}/{filename}` | 获取内置样图文件 |
| `GET` | `/api/source/{demo_id}` | 白名单读取真实算法源代码、文件路径、行数与数学原理 Markdown |
| `POST` | `/api/demos/{demo_id}/run` | 统一执行入口：`multipart/form-data`（`image`, 可选 `image2`, 可选 `sample_id`, `params` JSON 字符串） |

### 5.2 统一白盒响应结构（`AlgorithmResult`）

```json
{
  "demo_id": "moire-detect",
  "status": "ok",
  "summary": "检测到显著周期性高频尖峰，判定为高度疑似屏幕翻拍",
  "verdict": {
    "label": "RECAPTURED",
    "level": "danger",
    "score": 87.4
  },
  "metrics": [
    { "key": "peak_count", "label": "高频尖峰数", "value": "6", "unit": "个" },
    { "key": "hf_ratio", "label": "高频环带能量比", "value": "24.8", "unit": "%" }
  ],
  "extra": {
    "homography_matrix": null,
    "histograms": null,
    "detections": null,
    "corners": null
  },
  "output_image": "data:image/jpeg;base64,...",
  "steps": [
    {
      "id": "windowed_gray",
      "title": "1. 汉宁窗加权灰度图",
      "description": "消除图像边缘不连续导致的频谱十字泄漏",
      "duration_ms": 2.4,
      "image": "data:image/jpeg;base64,..."
    }
  ],
  "total_duration_ms": 34.6
}
```

### 5.3 WebSocket 协议

- **`WS /ws/yolo`**：
  - Client → Server：发送 JSON 控制消息 `{ type: "config", conf_thresh, iou_thresh, class_filter, roi }` 或 Binary JPEG 帧（宽约 640px，控制带宽与延迟）。
  - Server → Client：返回轻量 JSON `{ detections: [...], roi_count, class_counts, timing: { preprocess_ms, infer_ms, nms_ms, total_ms }, frame_size }`，**不回传整图**，由前端 Canvas 零卡顿叠加渲染。
- **`WS /ws/optical-flow`**：
  - Client → Server：发送配置 `{ type: "config", mode, winsize, motion_gain }` 或 Binary JPEG 帧（宽约 480px）。
  - Server → Client：返回 `{ image: "data:image/jpeg;base64,...", metrics: { mean_magnitude, active_ratio, dominant_angle, tracked_points }, duration_ms }`。

---

## 6. UI / UX 视觉与交互规范

### 6.1 视觉风格：精密光学仪器 / 现代科研实验室
- **色彩体系**：深炭色中性底色（`#090D16` 主背景、`#111827` 面板底、`#1E293B` 边框），避免鲜艳底色干扰视觉算法色彩判断；主强调色选用光学青（`#06B6D4`），状态色采用语义化工业标准（翠绿 PASS `#10B981`、琥珀 WARN `#F59E0B`、警示红 NG `#EF4444`）。
- **字体排版**：中文正文使用系统无衬线现代字体（`Inter` / `PingFang SC` / `Microsoft YaHei`），所有矩阵、耗时（`ms`）、FPS、像素坐标、源码均使用等宽字体（`JetBrains Mono` / `Consolas`）并启用 `tabular-nums` 防抖动。

### 6.2 页面结构
1. **Gallery 大厅首页 (`/`)**：
   - 紧凑高质感 Hero 区：展示 VisionLab 定位 + 实时环境引擎状态胶囊（`Python 3.12` / `OpenCV` / `ONNX CPU` / `MediaPipe WASM`）。
   - 分类筛选栏（全部 / 经典几何与文档 / 频域防伪与工业质检 / 深度学习与实时互动）+ 搜索过滤。
   - **9 张视觉预览卡片网格**：每张卡片展示真实算法效果缩略图、中英文名称、核心技术栈标签、运行端标注（`Python ONNX` / `OpenCV` / `60fps WASM`）、悬停微动效。
2. **统一算法工作台 (`/demo/:demoId`)**：
   - **顶栏**：返回 Gallery、Demo 快速切换下拉、标题与一句话定位、总耗时徽章、**「查看真实源码与原理」**按钮、Swagger `/docs` 外链。
   - **主画布区（左侧 ~68%）**：
     - 顶部视图模式切换：`卷帘对比 (Before/After)` | `白盒流水线步骤` | `交互标注 / 实时模式`（按 Demo 能力动态激活）。
     - 底部可横向滚动的**流水线缩略图胶片条**，点击任意步骤即可在大画布放大检视，并显示该步算法解释与耗时（ms）。
   - **控制与诊断侧栏（右侧 ~32%）**：
     - 输入源切换：内置样图缩略图选择（一键切样）+ 拖拽上传图片 + 摄像头启动按钮（支持摄像头类 Demo）。
     - 动态参数调节面板（带数值回显与“恢复默认”按钮，支持防抖实时重算）。
     - 诊断结论卡片：PASS/NG 或翻拍风险大徽章、结构化指标网格、$3\times 3$ 矩阵/直方图/缺陷列表、各阶段耗时分布条。
   - **右侧滑出式源码抽屉**：语法高亮展示真实算法源码 + 关键数学公式与架构解读 + 一键复制路径/代码。

---

## 7. 工程目录规划

```text
Computer-Vision-Demos/
├── SPEC.md                                 # 本项目工程规格文档
├── README.md                               # 启动、架构与部署说明
├── .gitignore
├── backend/                                # uv 管理的 Python 3.12 工程
│   ├── pyproject.toml
│   ├── uv.lock
│   ├── scripts/
│   │   ├── prepare_assets.py               # 下载公开素材 + 合成高精度基准样图
│   │   └── download_models.py              # 下载并校验轻量 ONNX 权重
│   ├── models/                             # ONNX 模型缓存目录 (gitignored)
│   ├── tests/                              # pytest 算法单元测试 & API 集成测试
│   └── app/
│       ├── main.py                         # FastAPI 入口 + CORS + 生产静态托管
│       ├── config.py                       # 路径与运行配置
│       ├── schemas.py                      # Pydantic v2 请求/响应统一模型
│       ├── registry.py                     # 9 大 Demo 元数据、参数定义、源码白名单注册表
│       ├── assets/
│       │   └── samples/                    # 按 demo_id 分类的内置样图
│       ├── api/
│       │   ├── routes.py                   # REST 接口 (/health, /demos, /source, /run)
│       │   └── ws.py                       # WebSocket 接口 (/ws/yolo, /ws/optical-flow)
│       └── algorithms/                     # 纯净解耦的 CV 核心算法层
│           ├── __init__.py
│           ├── pipeline.py                 # 白盒 Pipeline 上下文、图像编码、Profiling 工具
│           ├── document_rectify.py         # Demo 1: 文档/形状透视矫正
│           ├── feature_stitch.py           # Demo 2: 特征匹配与全景拼接
│           ├── moire_detect.py             # Demo 3: 2D FFT 翻拍摩尔纹检测与模拟
│           ├── defect_inspect.py           # Demo 4: 工业模板对齐与 SSIM 缺陷检测
│           ├── quality_enhance.py          # Demo 5: 清晰度诊断与低照度增强
│           ├── yolo_detect.py              # Demo 6: 纯 ONNX Runtime YOLOv8n 检测 + ROI
│           ├── matting.py                  # Demo 8: U²-Netp ONNX 抠图 + GrabCut 对比
│           └── optical_flow.py             # Demo 9: Farneback 稠密 / LK 稀疏光流
├── frontend/                               # React 19 + Vite + TypeScript 工程
│   ├── package.json
│   ├── vite.config.ts                      # 含 /api 与 /ws 代理配置
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── index.css
│       ├── types/cv.ts                     # 与后端 Schema 严格对齐的 TS 类型
│       ├── api/client.ts                   # REST & WebSocket 封装
│       ├── algorithms/
│       │   └── faceHandEngine.ts           # Demo 7: MediaPipe 3D 姿态解算 & 手势几何引擎 (供源码抽屉 ?raw 读取)
│       ├── components/
│       │   ├── LayoutHeader.tsx
│       │   ├── CompareSlider.tsx           # 丝滑 Before/After 卷帘对比器
│       │   ├── PipelineStrip.tsx           # 白盒流水线步骤胶片条与耗时剖析
│       │   ├── ParameterPanel.tsx          # 通用动态参数滑块/开关面板
│       │   ├── MetricsPanel.tsx            # 指标卡、3x3 矩阵、直方图 SVG、缺陷清单表
│       │   ├── SourceCodeDrawer.tsx        # 真实源码高亮与数学原理抽屉
│       │   └── ImageUploader.tsx           # 样图选择 + 拖拽上传组件
│       ├── pages/
│       │   ├── GalleryPage.tsx             # 展示大厅首页
│       │   └── DemoWorkbenchPage.tsx       # 通用工作台路由分发器
│       └── demos/
│           ├── StandardWorkbench.tsx       # 适用于单图/双图白盒后端 Demo（含文档角点拖拽扩展）
│           ├── CornerAdjustCanvas.tsx      # 文档矫正 4 角点交互画布
│           ├── YoloWorkbench.tsx           # YOLO 静态+摄像头 WebSocket + ROI 绘制工作台
│           ├── FaceHandWorkbench.tsx       # MediaPipe 468 点 3D 姿态 & 手势 60fps 工作台
│           └── OpticalFlowWorkbench.tsx    # 光流摄像头 WebSocket + 双帧分析工作台
└── scripts/
    ├── dev.ps1                             # Windows 一键启动前后端开发服务
    └── build.ps1                           # 生产构建（前端打包 + 后端自检）
```

---

## 8. 分阶段实施路线与验收标准

### 实施阶段
- **Phase 1：工程底座与素材模型就绪**
  - 使用 `uv` 初始化 Python 3.12 后端环境并安装核心依赖；初始化 React + Vite + Tailwind 前端工程。
  - 实现并运行 `prepare_assets.py`（获取公开真实样图 + 生成精密工业/摩尔纹/文档/光流基准样本）与 `download_models.py`（拉取 `yolov8n.onnx`、`u2netp.onnx`）。
- **Phase 2：后端核心算法与 API 实现**
  - 实现 `pipeline.py` 白盒基类与全部 8 个后端算法模块。
  - 实现 REST、Source Code Inspector、WebSocket（YOLO & 光流）接口并补全 `pytest` 自动化测试。
- **Phase 3：前端 Gallery 与全交互工作台构建**
  - 打造深色科研风格 Gallery 大厅与通用白盒工作台组件（卷帘对比、步骤条、直方图、矩阵展示、真实源码抽屉）。
  - 实现专属高互动画布：文档 4 角点拖拽、YOLO 摄像头 + ROI 绘制计数、MediaPipe 468 点 3D 姿态与手势 60fps 引擎、光流实时流。
- **Phase 4：端到端联调与实机验收**
  - 运行全部后端 `pytest` 单元测试与接口测试、前端 `tsc` 类型检查与生产构建。
  - 启动真实服务，逐一在浏览器中实测所有 9 个 Demo 的样图推理、参数重算、白盒步骤切换、源码抽屉、交互控件及控制台零报错验收。

### 验收标准（Definition of Done）
1. **算法真实可用**：全部 9 个 Demo 在内置样图上产出清晰、准确、符合视觉原理的结果；摩尔纹模拟器可稳定触发频谱峰与翻拍预警；工业质检可准确框出合成 PCB 缺陷并给出 NG 结论；文档矫正拖拽角点可实时重算。
2. **性能流畅**：单图经典 CV 算法响应 < 300ms；纯 CPU YOLOv8n 单图推理 < 150ms；U²-Netp 抠图 < 400ms；浏览器端 MediaPipe 摄像头追踪流畅不卡顿。
3. **工程整洁**：前后端无 TypeScript / Lint / Console 运行时错误；`pytest` 全部通过；`/docs` Swagger 文档完整可用；源码抽屉展示真实可执行代码。
4. **一键可运行**：提供清晰的 `README.md` 与 `scripts/dev.ps1`，本地一键起服务，并支持 `scripts/build.ps1` 验证生产单进程部署。
