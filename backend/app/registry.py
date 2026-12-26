"""Centralized registry of all 9 VisionLab CV demos, parameters, samples, and math notes."""

from __future__ import annotations

from pathlib import Path

from app.config import ALGORITHMS_DIR, SAMPLES_DIR
from app.schemas import DemoMetadata, ParamOption, ParamSpec, SampleItem

# Strict allowlist mapping demo_id -> real backend algorithm source file
SOURCE_FILE_MAP: dict[str, Path] = {
    "document-rectify": ALGORITHMS_DIR / "document_rectify.py",
    "feature-stitch": ALGORITHMS_DIR / "feature_stitch.py",
    "moire-detect": ALGORITHMS_DIR / "moire_detect.py",
    "defect-inspect": ALGORITHMS_DIR / "defect_inspect.py",
    "quality-enhance": ALGORITHMS_DIR / "quality_enhance.py",
    "yolo-detect": ALGORITHMS_DIR / "yolo_detect.py",
    "smart-matting": ALGORITHMS_DIR / "matting.py",
    "optical-flow": ALGORITHMS_DIR / "optical_flow.py",
}

MATH_NOTES: dict[str, str] = {
    "document-rectify": """### 核心数学原理：单应性投影与光照除法
1. **DLT 单应矩阵 $H \\in \\mathbb{R}^{3\\times 3}$**：给定文档四角点 $(x_i, y_i)$ 与目标矩形角点 $(u_i, v_i)$，满足齐次坐标投影关系 $\\mathbf{p}' \\sim H\\mathbf{p}$，由 4 组非共线对应点构成 8 个线性方程唯一求解自由度为 8 的单应矩阵。
2. **形态学光照除法去阴影**：利用大尺寸结构元膨胀与中值滤波估计平滑背景光照场 $I_{\\text{bg}}(x,y)$，通过反射率归一化 $I_{\\text{clean}} = \\text{clip}(255 \\cdot I / I_{\\text{bg}})$ 消除斜向阴影与暗角。""",
    "feature-stitch": """### 核心数学原理：尺度不变特征与 RANSAC 鲁棒估计
1. **Lowe's Ratio Test**：对每个描述子寻找最近邻 $d_1$ 与次近邻 $d_2$，仅保留满足 $d_1 < r \\cdot d_2$ 的高区分度匹配，大幅剔除重复纹理歧义。
2. **RANSAC 外点剔除**：反复随机采样 4 组对应点求解候选 $H$，统计重投影误差 $\\|\\mathbf{p}'_i - H\\mathbf{p}_i\\|_2 < \\tau$ 的内点集，在存在大量误匹配时仍能稳定恢复几何变换。
3. **距离变换羽化融合**：按两图有效区域到各自边界的欧氏距离权重 $w_1, w_2$ 进行线性混合，平滑过渡曝光差异。""",
    "moire-detect": """### 核心数学原理：二维傅里叶频谱与周期尖峰检测
1. **2D 汉宁窗加权**：$I_w(x,y) = (I(x,y)-\\mu)\\cdot w_{\\text{Hann}}(x)w_{\\text{Hann}}(y)$，消除图像有限边界截断造成的频谱十字星泄露。
2. **2D FFT 对数幅值谱**：$M(u,v) = \\log(1 + |\\mathcal{F}\\{I_w\\}(u,v)|)$。屏幕翻拍时相机传感器与 LCD 像素栅格形成空间拍频（摩尔纹），在频域中高频环带内表现为关于原点对称的离散尖峰。
3. **带通逆变换定位**：仅保留高显著度（SNR $> \\tau\\sigma$）尖峰邻域频谱并执行 $\\mathcal{F}^{-1}$，即可在空间域反演定位摩尔纹能量热力图。""",
    "defect-inspect": """### 核心数学原理：模板配准与结构相似性（SSIM）质检
1. **产线偏差配准**：使用 ORB + RANSAC 估计欧氏/相似变换（可选 ECC 亚像素精配准），消除工件摆放的平移与旋转偏移。
2. **光照统计匹配**：在有效重叠域内对齐均值与标准差，使不同曝光条件下的良品区域保持一致。
3. **混合误差与连通域测量**：结合 $1 - \\text{SSIM}(x,y)$ 结构误差与多通道色彩残差，经形态学开闭去噪后统计连通域面积并执行 PASS/NG 判定。""",
    "quality-enhance": """### 核心数学原理：无参考清晰度评估与多尺度光照增强
1. **清晰度指标**：Laplacian 方差 $\\text{Var}(\\nabla^2 I)$ 对高频边缘极其敏感，失焦/运动模糊时显著骤降；Tenengrad 梯度均值 $\\mathbb{E}[\\sqrt{G_x^2 + G_y^2}]$ 衡量整体边缘锐度。
2. **LAB CLAHE 与多尺度 Retinex**：在 CIELAB 亮度通道 $L$ 执行对比度受限自适应直方图均衡以防色偏；MSR 通过多尺度高斯卷积分离光照分量并恢复暗部反射细节。""",
    "yolo-detect": """### 核心数学原理：端到端单阶段检测与纯 NumPy 向量化 NMS
1. **Letterbox 等比缩放**：将任意尺寸输入等比嵌入 $640\\times 640$ 张量，记录缩放因子 $s$ 与填充偏移 $(p_x, p_y)$，推理后精确反算回原图坐标。
2. **ONNX Runtime 纯 CPU 推理**：直接执行 `yolov8n.onnx` 计算图输出 `[1, 84, 8400]` 预测张量，零 PyTorch 运行时依赖。
3. **类别感知向量化 NMS**：按置信度降序排序并利用坐标偏移隔离不同类别，迭代抑制 $\\text{IoU} > \\tau$ 的冗余框，再对框中心点执行 ROI 区域命中统计。""",
    "smart-matting": """### 核心数学原理：显著性深度网络与 Alpha Matte 合成
1. **U²-Netp 嵌套 U 型结构**：轻量 4.5MB ONNX 模型通过多尺度 RSU 模块同时捕获全局语义轮廓与精细发丝边缘，输出连续前景概率图 $\\alpha \\in [0,1]$。
2. **Alpha 合成方程**：$C_{\\text{out}} = \\alpha F + (1 - \\alpha) B$，支持透明 PNG、大光圈景深虚化及背景替换，并可一键切换传统图割算法（GrabCut）进行直观对比。""",
    "optical-flow": """### 核心数学原理：亮度恒常假设与稠密/稀疏光流
1. **光流基本方程**：假设短时间间隔内像素亮度恒定 $I(x+u, y+v, t+1) = I(x,y,t)$，一阶泰勒展开得 $I_x u + I_y v + I_t = 0$。
2. **Farneback 稠密光流**：利用二次多项式近似局部邻域信号并引入多尺度图像金字塔，求解全图每个像素的速度矢量 $(u,v)$，用 HSV 色相编码方向、亮度编码速率。
3. **Lucas-Kanade 稀疏光流**：追踪 Shi-Tomasi 强角点并在局部窗口内最小二乘求解位移向量。""",
}


def _sample(demo_id: str, sid: str, label: str, desc: str, fn1: str, fn2: str | None = None) -> SampleItem | None:
    p1 = SAMPLES_DIR / demo_id / fn1
    if not p1.exists():
        return None
    if fn2 is not None and not (SAMPLES_DIR / demo_id / fn2).exists():
        return None
    return SampleItem(
        id=sid,
        label=label,
        description=desc,
        image_url=f"/api/samples/{demo_id}/{fn1}",
        image2_url=f"/api/samples/{demo_id}/{fn2}" if fn2 else None,
        filename=fn1,
        filename2=fn2,
    )


def _valid_samples(items: list[SampleItem | None]) -> list[SampleItem]:
    return [x for x in items if x is not None]


def get_all_demos() -> list[DemoMetadata]:
    doc_samples = _valid_samples([
        _sample("document-rectify", "spec_sheet", "倾斜技术规格文档", "强透视畸变 + 渐变光照阴影的 A4 技术文档", "tilted_spec_sheet.jpg"),
        _sample("document-rectify", "access_card", "斜拍实验室工牌", "深色桌面上的倾斜门禁卡，测试自动四角定位", "tilted_access_card.jpg"),
    ])

    stitch_samples = _valid_samples([
        _sample("feature-stitch", "skyline", "城市天际线双视角", "带 40% 重叠、视角透视倾角与曝光差异的城市夜景", "skyline_left.jpg", "skyline_right.jpg"),
        _sample("feature-stitch", "harbor", "实景码头重叠全景", "OpenCV 经典实景重叠双视角测试集", "harbor_left.jpg", "harbor_right.jpg"),
    ])

    moire_samples = _valid_samples([
        _sample("moire-detect", "recapture", "屏幕翻拍摩尔纹图", "典型 LCD 子像素栅格干涉翻拍样本（频域多峰）", "screen_recapture_moire.jpg"),
        _sample("moire-detect", "clean", "原始实拍无摩尔纹图", "正常实拍基准图（可开启右侧模拟器现场注入摩尔纹）", "clean_original.jpg"),
        _sample("moire-detect", "doc_moire", "屏幕翻拍文档图", "对着显示器翻拍文档页，呈现斜向干涉条纹", "document_recapture_moire.jpg"),
    ])

    defect_samples = _valid_samples([
        _sample("defect-inspect", "pcb_aoi", "PCB 电路板 AOI 质检", "含旋转偏移 + 铜箔划痕/焊盘缺失/元件漏贴/烧蚀污渍", "pcb_golden.jpg", "pcb_defect.jpg"),
        _sample("defect-inspect", "cnc_flange", "精密 CNC 金属法兰", "含偏移旋转 + 边缘崩缺 + 表面深划痕缺陷", "flange_golden.jpg", "flange_defect.jpg"),
    ])

    quality_samples = _valid_samples([
        _sample("quality-enhance", "lowlight", "严重欠曝低照度图", "暗部细节几乎丢失，测试 Retinex / CLAHE 提亮恢复", "lowlight_underexposed.jpg"),
        _sample("quality-enhance", "blurry", "运动与失焦模糊图", "检验 Laplacian 方差与清晰度热力图诊断能力", "motion_defocus_blur.jpg"),
        _sample("quality-enhance", "sharp", "清晰基准参考图", "高锐度正常曝光对照图", "sharp_reference.jpg"),
    ])

    yolo_samples = _valid_samples([
        _sample("yolo-detect", "street_bus", "街头公交与行人", "经典多目标场景（bus / person / stop sign）", "street_bus.jpg"),
        _sample("yolo-detect", "people_scene", "多人物与服饰场景", "多目标置信度与 NMS 阈值对比", "people_scene.jpg"),
        _sample("yolo-detect", "sports_field", "球场运动目标", "人像与运动球类小目标检测", "sports_field.jpg"),
    ])

    face_samples = _valid_samples([
        _sample("face-hand-3d", "portrait", "正面人像静态参考", "无摄像头时也可用于静态人脸 468 点网格与姿态测试", "portrait_face.jpg"),
    ])

    matting_samples = _valid_samples([
        _sample("smart-matting", "portrait", "人物主体前景抠图", "对比 U²-Netp 深度学习与传统 GrabCut 边缘精度", "portrait_subject.jpg"),
        _sample("smart-matting", "action", "运动主体抠图", "复杂草地背景下的显著性前景分离", "action_subject.jpg"),
    ])

    flow_samples = _valid_samples([
        _sample("optical-flow", "turbine_motion", "旋转涡轮与双向滑块", "左轮旋转（全向色轮）+ 右侧双滑块反向平移运动帧对", "motion_frame_t0.jpg", "motion_frame_t1.jpg"),
    ])

    return [
        DemoMetadata(
            id="document-rectify",
            title="智能文档与形状矫正",
            subtitle="Document Dewarping & Homography",
            category="geometry",
            category_label="几何与文档",
            runtime="backend_rest",
            runtime_badge="OpenCV · DLT",
            description="自动定位文档四角点、支持画布手动拖拽微调、求解 3×3 单应矩阵透视矫正并消除不均匀光照阴影。",
            tags=["Homography", "Canny", "拖拽调角点", "阴影消除"],
            interactive_mode="corner_drag",
            thumbnail_url=doc_samples[0].image_url if doc_samples else "",
            samples=doc_samples,
            params=[
                ParamSpec(name="enhance_mode", label="扫描件增强模式", type="select", default="de_shadow", options=[
                    ParamOption(value="de_shadow", label="彩色光照去阴影 (推荐)"),
                    ParamOption(value="scan_bw", label="高对比黑白扫描件"),
                    ParamOption(value="none", label="仅透视矫正 (原色)"),
                ]),
                ParamSpec(name="canny_low", label="Canny 低阈值", type="slider", default=50, min=15, max=150, step=5),
                ParamSpec(name="canny_high", label="Canny 高阈值", type="slider", default=150, min=80, max=250, step=5),
                ParamSpec(name="auto_crop_margin", label="安全内缩裁边 (px)", type="slider", default=4, min=0, max=20, step=1),
            ],
        ),
        DemoMetadata(
            id="feature-stitch",
            title="特征匹配与全景拼接",
            subtitle="Feature Matching & Panorama Stitching",
            category="geometry",
            category_label="几何与文档",
            runtime="backend_rest",
            runtime_badge="SIFT · RANSAC",
            description="支持切换 SIFT / Affine-SIFT / ORB 特征子，白盒展示 RANSAC 绿色内点与红色外点剔除过程，并执行羽化无痕融合。",
            tags=["SIFT / ASIFT", "Lowe Ratio", "RANSAC 内外点", "羽化融合"],
            dual_input=True,
            thumbnail_url=stitch_samples[0].image_url if stitch_samples else "",
            samples=stitch_samples,
            params=[
                ParamSpec(name="detector", label="局部特征提取器", type="select", default="SIFT", options=[
                    ParamOption(value="SIFT", label="SIFT (高精度尺度不变描述子)"),
                    ParamOption(value="ASIFT", label="Affine-SIFT (大视角仿射不变)"),
                    ParamOption(value="ORB", label="ORB (高速二进制描述子)"),
                ]),
                ParamSpec(name="ratio_thresh", label="Lowe's Ratio 阈值", type="slider", default=0.75, min=0.50, max=0.90, step=0.05),
                ParamSpec(name="ransac_reproj_thresh", label="RANSAC 重投影容差 (px)", type="slider", default=4.0, min=1.0, max=10.0, step=0.5),
                ParamSpec(name="blend_mode", label="重叠区融合方式", type="select", default="feather", options=[
                    ParamOption(value="feather", label="距离变换羽化融合"),
                    ParamOption(value="overlay", label="直接硬拼接 (观察接缝)"),
                ]),
            ],
        ),
        DemoMetadata(
            id="moire-detect",
            title="翻拍识别与摩尔纹检测",
            subtitle="2D FFT Moiré & Screen Recapture Forensics",
            category="forensics",
            category_label="频域与质检",
            runtime="backend_rest",
            runtime_badge="2D FFT · DSP",
            description="2D 汉宁窗加权傅里叶频谱白盒可视化，精准定位屏幕翻拍周期尖峰并反演空间热力图，内置实时摩尔纹注入实验室。",
            tags=["2D FFT", "频谱尖峰", "防翻拍", "内置摩尔纹模拟器"],
            thumbnail_url=moire_samples[0].image_url if moire_samples else "",
            samples=moire_samples,
            params=[
                ParamSpec(name="simulate_moire", label="🧪 启用实时摩尔纹注入器", type="toggle", default=False, description="在当前正常图上实时合成屏幕子像素摩尔纹以验证检测灵敏度"),
                ParamSpec(name="sim_frequency", label="注入摩尔纹频率", type="slider", default=0.22, min=0.10, max=0.35, step=0.01),
                ParamSpec(name="sim_angle", label="注入摩尔纹倾角 (°)", type="slider", default=32, min=0, max=175, step=5),
                ParamSpec(name="sim_strength", label="注入摩尔纹强度", type="slider", default=0.36, min=0.10, max=0.65, step=0.02),
                ParamSpec(name="inner_radius_ratio", label="高频环带内径比例", type="slider", default=0.12, min=0.06, max=0.30, step=0.02),
                ParamSpec(name="peak_snr_thresh", label="尖峰显著度阈值 (σ)", type="slider", default=3.4, min=2.2, max=6.0, step=0.2),
            ],
        ),
        DemoMetadata(
            id="defect-inspect",
            title="工业视觉 AOI 缺陷质检",
            subtitle="Template Alignment & SSIM Defect Inspection",
            category="forensics",
            category_label="频域与质检",
            runtime="backend_rest",
            runtime_badge="AOI · SSIM",
            description="针对旋转偏移工件自动模板对齐与光照归一化，融合 SSIM 结构差分定位划痕/缺件/污渍，输出量化 PASS/NG 报告。",
            tags=["模板对齐", "SSIM", "形态学滤波", "PASS/NG"],
            dual_input=True,
            thumbnail_url=defect_samples[0].image_url if defect_samples else "",
            samples=defect_samples,
            params=[
                ParamSpec(name="align_method", label="几何对齐算法", type="select", default="homography", options=[
                    ParamOption(value="homography", label="ORB + RANSAC 刚体配准"),
                    ParamOption(value="homography_ecc", label="ORB + ECC 亚像素精配准"),
                    ParamOption(value="none", label="关闭对齐 (对比偏移影响)"),
                ]),
                ParamSpec(name="sensitivity", label="瑕疵检测灵敏度", type="slider", default=0.55, min=0.15, max=0.95, step=0.05),
                ParamSpec(name="min_defect_area", label="最小缺陷面积过滤 (px²)", type="slider", default=80, min=20, max=500, step=10),
                ParamSpec(name="morph_kernel", label="形态学去噪核尺寸", type="slider", default=5, min=3, max=11, step=2),
                ParamSpec(name="ng_area_threshold", label="NG 判定面积门槛 (px²)", type="slider", default=120, min=40, max=1000, step=20),
            ],
        ),
        DemoMetadata(
            id="quality-enhance",
            title="画质诊断与低照度增强",
            subtitle="Sharpness Metrics & Radiometric Enhancement",
            category="forensics",
            category_label="频域与质检",
            runtime="backend_rest",
            runtime_badge="CLAHE · Retinex",
            description="融合 Laplacian 方差、Tenengrad 与 FFT 诊断失焦模糊，对比 CLAHE / 多尺度 Retinex / Gamma 暗部增强及直方图演化。",
            tags=["失焦诊断", "CLAHE", "Retinex", "直方图对比"],
            thumbnail_url=quality_samples[0].image_url if quality_samples else "",
            samples=quality_samples,
            params=[
                ParamSpec(name="method", label="光照增强算法", type="select", default="auto_combo", options=[
                    ParamOption(value="auto_combo", label="自适应 Gamma + LAB CLAHE"),
                    ParamOption(value="clahe", label="LAB 空间局部 CLAHE"),
                    ParamOption(value="retinex", label="多尺度 Retinex (MSR)"),
                    ParamOption(value="gamma", label="纯非线性 Gamma 校正"),
                ]),
                ParamSpec(name="clahe_clip", label="CLAHE 对比度限幅", type="slider", default=3.0, min=1.0, max=8.0, step=0.5),
                ParamSpec(name="gamma", label="Gamma 校正系数", type="slider", default=1.5, min=0.4, max=2.6, step=0.1),
                ParamSpec(name="sharpen_amount", label="Unsharp Mask 锐化强度", type="slider", default=0.6, min=0.0, max=2.0, step=0.1),
            ],
        ),
        DemoMetadata(
            id="yolo-detect",
            title="实时目标检测与 ROI 计数",
            subtitle="Pure ONNX YOLOv8n & Interactive Zone Counter",
            category="deep_learning",
            category_label="深度学习与实时",
            runtime="backend_ws",
            runtime_badge="ONNX CPU · WS",
            description="零 PyTorch 依赖的纯 ONNX Runtime YOLOv8n 推理与 NumPy 向量化 NMS，支持单图白盒拆解、摄像头实时流与 ROI 区域计数。",
            tags=["YOLOv8n ONNX", "纯 CPU 毫秒级", "摄像头实时", "ROI 计数"],
            supports_webcam=True,
            interactive_mode="yolo_roi",
            thumbnail_url=yolo_samples[0].image_url if yolo_samples else "",
            samples=yolo_samples,
            params=[
                ParamSpec(name="conf_thresh", label="置信度阈值 (Confidence)", type="slider", default=0.35, min=0.10, max=0.85, step=0.05),
                ParamSpec(name="iou_thresh", label="NMS IoU 抑制阈值", type="slider", default=0.45, min=0.15, max=0.85, step=0.05),
                ParamSpec(name="roi_enabled", label="启用 ROI 关注区计数", type="toggle", default=True),
            ],
        ),
        DemoMetadata(
            id="face-hand-3d",
            title="人脸 3D 姿态与手势追踪",
            subtitle="60fps Browser Edge Face Mesh & Hand Landmarks",
            category="deep_learning",
            category_label="深度学习与实时",
            runtime="browser_wasm",
            runtime_badge="60fps WASM",
            description="浏览器端 MediaPipe WASM/WebGL 零延迟实测：468 点人脸网格 + 3D 头部欧拉角坐标轴 + 眨眼监测，以及双手 21 点手势识别。",
            tags=["468 Face Mesh", "3D Head Pose", "手势识别", "60fps 端侧"],
            supports_webcam=True,
            interactive_mode="mediapipe_edge",
            thumbnail_url=face_samples[0].image_url if face_samples else "",
            samples=face_samples,
            params=[],
        ),
        DemoMetadata(
            id="smart-matting",
            title="智能前景抠图与背景替换",
            subtitle="U²-Netp ONNX Matting vs Classic GrabCut",
            category="deep_learning",
            category_label="深度学习与实时",
            runtime="backend_rest",
            runtime_badge="U²-Netp ONNX",
            description="4.5MB 轻量 U²-Netp ONNX 模型实时输出精细 Alpha Matte，支持一键与传统 GrabCut 对比、大光圈景深虚化及真透明 PNG 导出。",
            tags=["U²-Netp ONNX", "Alpha Matte", "GrabCut 对比", "透明 PNG"],
            thumbnail_url=matting_samples[0].image_url if matting_samples else "",
            samples=matting_samples,
            params=[
                ParamSpec(name="engine", label="分割引擎对比", type="select", default="u2netp_onnx", options=[
                    ParamOption(value="u2netp_onnx", label="U²-Netp 轻量 ONNX (深度学习)"),
                    ParamOption(value="grabcut_classic", label="OpenCV GrabCut (传统图割)"),
                ]),
                ParamSpec(name="bg_mode", label="背景合成模式", type="select", default="blur", options=[
                    ParamOption(value="blur", label="大光圈景深虚化"),
                    ParamOption(value="transparent", label="透明通道预览 (PNG)"),
                    ParamOption(value="custom_bg", label="城市夜景虚化替换"),
                    ParamOption(value="solid_blue", label="蓝底棚拍证件照"),
                    ParamOption(value="solid_white", label="纯白电商白底图"),
                ]),
                ParamSpec(name="alpha_threshold", label="前景中心阈值", type="slider", default=0.35, min=0.10, max=0.80, step=0.05),
                ParamSpec(name="edge_feather", label="边缘羽化半径 (px)", type="slider", default=3, min=0, max=12, step=1),
                ParamSpec(name="blur_strength", label="背景虚化强度", type="slider", default=29, min=7, max=59, step=4),
            ],
        ),
        DemoMetadata(
            id="optical-flow",
            title="光流场与运动轨迹分析",
            subtitle="Farneback Dense Flow & Lucas-Kanade Tracking",
            category="deep_learning",
            category_label="深度学习与实时",
            runtime="backend_ws",
            runtime_badge="Optical Flow · WS",
            description="支持摄像头实时流与双帧运动分析：Farneback 稠密光流 HSV 方向色轮、矢量箭头场、运动热力图及 Lucas-Kanade 稀疏特征追踪。",
            tags=["Farneback 稠密", "LK 稀疏追踪", "HSV 色轮", "摄像头实时"],
            dual_input=True,
            supports_webcam=True,
            interactive_mode="optical_flow_ws",
            thumbnail_url=flow_samples[0].image_url if flow_samples else "",
            samples=flow_samples,
            params=[
                ParamSpec(name="mode", label="光流渲染模式", type="select", default="dense_hsv", options=[
                    ParamOption(value="dense_hsv", label="Farneback 稠密光流 (HSV 色轮)"),
                    ParamOption(value="dense_arrows", label="Farneback 网格矢量箭头"),
                    ParamOption(value="motion_heatmap", label="运动速率热力图"),
                    ParamOption(value="sparse_tracks", label="Lucas-Kanade 稀疏角点追踪"),
                ]),
                ParamSpec(name="winsize", label="金字塔窗口尺寸", type="slider", default=15, min=9, max=31, step=2),
                ParamSpec(name="motion_gain", label="运动可视化增益", type="slider", default=3.5, min=1.0, max=8.0, step=0.5),
            ],
        ),
    ]


def get_demo_map() -> dict[str, DemoMetadata]:
    return {d.id: d for d in get_all_demos()}
