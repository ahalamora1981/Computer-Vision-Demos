"""Prepare built-in sample assets for VisionLab.

Strategy:
1. Prefer fetching real open-license sample photos (OpenCV/Ultralytics public sample repos)
   for natural scenes (object detection, matting, stitching, enhancement, face).
2. Programmatically synthesize ultra-crisp, physically grounded benchmark datasets for
   document perspective/shadow rectification, screen moire recapture, PCB/industrial AOI
   defect inspection, and optical flow motion pairs.
3. Provide robust local fallbacks if any external image URL is unreachable.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import httpx
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BACKEND_DIR / "app" / "assets" / "samples"


def save_jpg(path: Path, img: np.ndarray, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])


def fetch_image(urls: list[str], max_dim: int = 1280) -> np.ndarray | None:
    for url in urls:
        try:
            resp = httpx.get(url, follow_redirects=True, timeout=25.0)
            resp.raise_for_status()
            arr = np.frombuffer(resp.content, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None or img.shape[0] < 120 or img.shape[1] < 120:
                continue
            h, w = img.shape[:2]
            scale = min(1.0, max_dim / max(h, w))
            if scale < 1.0:
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            print(f"[FETCH OK] {url} -> {img.shape[1]}x{img.shape[0]}")
            return img
        except Exception as exc:
            print(f"[FETCH WARN] {url}: {exc}")
    return None


# ---------------------------------------------------------------------------
# 1. Document Rectification samples
# ---------------------------------------------------------------------------
def build_document_samples() -> None:
    out_dir = SAMPLES_DIR / "document-rectify"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Create a crisp synthetic A4 engineering specification page
    pw, ph = 640, 880
    page = np.full((ph, pw, 3), (246, 244, 240), dtype=np.uint8)

    # Subtle paper grain
    rng = np.random.default_rng(42)
    grain = rng.normal(0, 2.5, page.shape).astype(np.int16)
    page = np.clip(page.astype(np.int16) + grain, 0, 255).astype(np.uint8)

    # Header banner & typography
    cv2.rectangle(page, (40, 40), (pw - 40, 118), (32, 46, 72), -1)
    cv2.putText(page, "VISIONLAB TECHNICAL SPECIFICATION", (58, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 248, 252), 2, cv2.LINE_AA)
    cv2.putText(page, "DOC-ID: VL-2026-CV01   |   REV 3.2   |   CONFIDENTIAL", (58, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 210, 235), 1, cv2.LINE_AA)

    # Section title & paragraphs
    y = 160
    cv2.putText(page, "1. Perspective Homography & Radiometric Calibration", (42, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (25, 35, 50), 2, cv2.LINE_AA)
    cv2.line(page, (42, y + 10), (pw - 42, y + 10), (60, 120, 165), 2)

    lines = [
        "Given four non-collinear correspondence points (xi, yi) -> (ui, vi),",
        "the 3x3 projective homography matrix H maps the tilted document",
        "plane back onto a canonical metric coordinate grid via DLT.",
        "Uneven ambient illumination is estimated through morphological",
        "closing and compensated by radiometric division normalization.",
    ]
    y += 42
    for ln in lines:
        cv2.putText(page, ln, (46, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (45, 50, 58), 1, cv2.LINE_AA)
        y += 28

    # Structured table
    y += 18
    cv2.putText(page, "2. Benchmark Calibration Table", (42, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (25, 35, 50), 2, cv2.LINE_AA)
    y += 20
    table_top = y
    rows = [
        ("Module", "Algorithm", "Latency", "Status"),
        ("Rectify", "DLT Homography", "18.4 ms", "PASS"),
        ("Moire", "2D Hann + FFT", "26.1 ms", "PASS"),
        ("Defect", "ORB + ECC + SSIM", "44.7 ms", "PASS"),
        ("Detect", "YOLOv8n ONNX", "58.2 ms", "PASS"),
    ]
    col_x = [44, 175, 380, 495, pw - 44]
    row_h = 38
    for r_idx, row in enumerate(rows):
        ry1 = table_top + r_idx * row_h
        ry2 = ry1 + row_h
        if r_idx == 0:
            cv2.rectangle(page, (col_x[0], ry1), (col_x[-1], ry2), (222, 232, 242), -1)
        elif r_idx % 2 == 0:
            cv2.rectangle(page, (col_x[0], ry1), (col_x[-1], ry2), (238, 240, 243), -1)
        cv2.rectangle(page, (col_x[0], ry1), (col_x[-1], ry2), (140, 150, 165), 1)
        for c_idx, cell in enumerate(row):
            color = (22, 115, 65) if cell == "PASS" else (30, 35, 45)
            thick = 2 if (r_idx == 0 or cell == "PASS") else 1
            cv2.putText(page, cell, (col_x[c_idx] + 10, ry1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, thick, cv2.LINE_AA)
    for cx in col_x[1:-1]:
        cv2.line(page, (cx, table_top), (cx, table_top + len(rows) * row_h), (140, 150, 165), 1)

    # Geometric diagram & synthetic QR stamp at bottom
    y = table_top + len(rows) * row_h + 36
    cv2.rectangle(page, (44, y), (370, y + 175), (236, 240, 246), -1)
    cv2.rectangle(page, (44, y), (370, y + 175), (90, 110, 135), 1)
    cv2.putText(page, "OPTICAL AXIS PROFILE", (60, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 60, 90), 1, cv2.LINE_AA)
    pts = []
    for i in range(60):
        px = 64 + i * 4.8
        py = y + 115 - 42 * math.sin(i * 0.24) * math.exp(-abs(i - 30) / 35.0)
        pts.append((int(px), int(py)))
    cv2.polylines(page, [np.array(pts, dtype=np.int32)], False, (18, 125, 175), 2, cv2.LINE_AA)
    cv2.line(page, (60, y + 145), (350, y + 145), (100, 110, 125), 1)

    # QR-like calibration fiducial
    qx, qy, qs = 445, y + 10, 145
    cv2.rectangle(page, (qx, qy), (qx + qs, qy + qs), (255, 255, 255), -1)
    cv2.rectangle(page, (qx, qy), (qx + qs, qy + qs), (35, 35, 40), 2)
    cell_n = 11
    step = (qs - 16) // cell_n
    qr_rng = np.random.default_rng(7)
    for r in range(cell_n):
        for c in range(cell_n):
            is_finder = (r < 3 and c < 3) or (r < 3 and c >= cell_n - 3) or (r >= cell_n - 3 and c < 3)
            if is_finder or qr_rng.random() > 0.48:
                x0 = qx + 8 + c * step
                y0 = qy + 8 + r * step
                cv2.rectangle(page, (x0, y0), (x0 + step - 1, y0 + step - 1), (25, 28, 35), -1)

    # Signature footer
    cv2.line(page, (44, ph - 66), (260, ph - 66), (70, 75, 85), 1)
    cv2.putText(page, "Approved By: VisionLab QA Engine", (44, ph - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 85, 95), 1, cv2.LINE_AA)
    cv2.circle(page, (530, ph - 68), 32, (45, 55, 185), 2, cv2.LINE_AA)
    cv2.putText(page, "QA OK", (507, ph - 63), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (45, 55, 185), 2, cv2.LINE_AA)

    # Place onto a dark slate desk background with strong perspective warp + uneven shadow
    canvas_w, canvas_h = 1080, 860
    desk = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    for row in range(canvas_h):
        shade = 38 + int(18 * (row / canvas_h))
        desk[row, :] = (shade + 8, shade + 2, shade - 4)
    # Subtle wood/desk horizontal texture
    wood = rng.normal(0, 4.0, (canvas_h, 1, 1))
    desk = np.clip(desk.astype(np.float32) + wood, 0, 255).astype(np.uint8)

    src_pts = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
    dst_pts = np.array([[255, 95], [825, 155], [915, 765], [155, 720]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)

    warped = cv2.warpPerspective(page, H, (canvas_w, canvas_h), flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, dtype=np.uint8), H, (canvas_w, canvas_h))

    # Drop shadow under paper
    shadow_mask = cv2.GaussianBlur(mask, (41, 41), 16)
    shadow_factor = 1.0 - 0.55 * (shadow_mask.astype(np.float32) / 255.0)
    desk = (desk.astype(np.float32) * shadow_factor[..., None]).astype(np.uint8)

    # Composite page
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    comp = (warped.astype(np.float32) * alpha + desk.astype(np.float32) * (1.0 - alpha))

    # Add realistic uneven directional shadow across bottom-right of document
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    diag = (xx / canvas_w) * 0.65 + (yy / canvas_h) * 0.65
    illum = 1.08 - 0.42 * np.clip((diag - 0.55) / 0.65, 0.0, 1.0)
    # Also cast a soft diagonal hand/lamp shadow band
    band = np.exp(-(((xx - 0.72 * canvas_w) + 0.55 * (yy - 0.55 * canvas_h)) / 180.0) ** 2)
    illum = illum * (1.0 - 0.24 * band)
    comp = np.clip(comp * illum[..., None], 0, 255).astype(np.uint8)

    save_jpg(out_dir / "tilted_spec_sheet.jpg", comp)

    # Second sample: tilted ID / badge card at a different angle on a dark fabric mat
    card = np.full((380, 620, 3), (242, 246, 250), dtype=np.uint8)
    cv2.rectangle(card, (0, 0), (620, 92), (18, 92, 138), -1)
    cv2.putText(card, "ENGINEERING LAB ACCESS PASS", (28, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(card, (30, 120), (195, 330), (210, 222, 235), -1)
    cv2.circle(card, (112, 195), 42, (95, 118, 145), -1)
    cv2.ellipse(card, (112, 315), (62, 55), 0, 180, 360, (70, 92, 118), -1)
    cv2.putText(card, "NAME: DR. LIN CHEN", (225, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 40, 55), 2, cv2.LINE_AA)
    cv2.putText(card, "DEPT: COMPUTER VISION R&D", (225, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (55, 68, 85), 1, cv2.LINE_AA)
    cv2.putText(card, "CLEARANCE: LEVEL 4 - OPTICAL", (225, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (16, 125, 85), 2, cv2.LINE_AA)
    cv2.putText(card, "ID: CV-8842-9910", (225, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 40, 55), 2, cv2.LINE_AA)
    for i in range(42):
        bx = 225 + i * 8
        bw = 4 if (i * 7 + 3) % 3 == 0 else 2
        cv2.rectangle(card, (bx, 312), (bx + bw, 355), (25, 28, 35), -1)

    desk2 = np.full((720, 960, 3), (36, 40, 48), dtype=np.uint8)
    src2 = np.array([[0, 0], [619, 0], [619, 379], [0, 379]], dtype=np.float32)
    dst2 = np.array([[140, 185], [765, 105], [845, 510], [215, 615]], dtype=np.float32)
    H2 = cv2.getPerspectiveTransform(src2, dst2)
    w2 = cv2.warpPerspective(card, H2, (960, 720), flags=cv2.INTER_CUBIC)
    m2 = cv2.warpPerspective(np.full((380, 620), 255, dtype=np.uint8), H2, (960, 720))
    a2 = (m2.astype(np.float32) / 255.0)[..., None]
    comp2 = np.clip(w2 * a2 + desk2 * (1.0 - a2), 0, 255).astype(np.uint8)
    save_jpg(out_dir / "tilted_access_card.jpg", comp2)


# ---------------------------------------------------------------------------
# 2. Natural photos (YOLO, Matting, Stitching, Quality, Face) + Moire
# ---------------------------------------------------------------------------
def synthesize_rich_landscape(w: int = 1400, h: int = 640) -> np.ndarray:
    """Fallback richly textured architectural skyline for stitching/moire/enhance."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Twilight sky gradient
    for y in range(h):
        t = y / h
        img[y, :] = (
            int(155 * (1 - t) + 55 * t),
            int(110 * (1 - t) + 72 * t),
            int(72 * (1 - t) + 125 * t),
        )
    # Distant mountains
    pts = [(0, h)]
    for x in range(0, w + 20, 20):
        my = int(h * 0.52 - 55 * math.sin(x * 0.008) - 28 * math.cos(x * 0.023))
        pts.append((x, my))
    pts.append((w, h))
    cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], (75, 62, 58))

    # Detailed cityscape skyline with textured windows (great for SIFT/ORB keypoints)
    rng = np.random.default_rng(101)
    x = 20
    while x < w - 60:
        bw = int(rng.integers(55, 115))
        bh = int(rng.integers(140, 340))
        by = h - bh
        color = tuple(int(c) for c in rng.integers(32, 85, size=3))
        cv2.rectangle(img, (x, by), (x + bw, h), color, -1)
        cv2.rectangle(img, (x, by), (x + bw, h), (110, 125, 145), 1)
        for wy in range(by + 14, h - 18, 18):
            for wx in range(x + 10, x + bw - 12, 16):
                lit = rng.random() > 0.35
                wc = (170, 225, 250) if lit else (35, 42, 52)
                cv2.rectangle(img, (wx, wy), (wx + 8, wy + 10), wc, -1)
        # Roof antenna
        if rng.random() > 0.5:
            cx = x + bw // 2
            cv2.line(img, (cx, by), (cx, by - 35), (160, 175, 195), 2)
            cv2.circle(img, (cx, by - 35), 3, (60, 80, 240), -1)
        x += bw + int(rng.integers(6, 22))
    return img


def apply_realistic_moire(img: np.ndarray, freq: float = 0.21, angle_deg: float = 28.0, strength: float = 0.34) -> np.ndarray:
    """Simulate physical LCD screen recapture moire interference + subpixel grid."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = math.radians(angle_deg)
    u = xx * math.cos(rad) + yy * math.sin(rad)
    v = -xx * math.sin(rad) + yy * math.cos(rad)

    # Primary interference beat + secondary orthogonal LCD matrix grid
    wave_r = np.sin(2.0 * math.pi * freq * u)
    wave_g = np.sin(2.0 * math.pi * (freq * 1.015) * u + 2.09)
    wave_b = np.sin(2.0 * math.pi * (freq * 0.985) * u + 4.18)
    grid_v = 0.55 * np.sin(2.0 * math.pi * (freq * 1.32) * v)

    # Low-frequency beating envelope (characteristic rainbow moire fringes)
    beat = 0.65 + 0.35 * np.sin(2.0 * math.pi * 0.012 * (xx * 0.7 + yy * 0.4))

    pattern = np.stack([wave_b + grid_v, wave_g + grid_v, wave_r + grid_v], axis=-1)
    out = img.astype(np.float32) * (1.0 + strength * 0.55 * beat[..., None] * pattern)
    # Slight screen glare / blue-shift characteristic of LCD recapture
    out[..., 0] = out[..., 0] * 1.05 + 6.0
    return np.clip(out, 0, 255).astype(np.uint8)


def build_natural_and_moire_samples() -> None:
    # 1) YOLO samples (classic OpenCV / Ultralytics public samples)
    yolo_dir = SAMPLES_DIR / "yolo-detect"
    bus_img = fetch_image([
        "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/bus.jpg",
        "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg",
    ], max_dim=1080)
    if bus_img is not None:
        save_jpg(yolo_dir / "street_bus.jpg", bus_img)

    zidane_img = fetch_image([
        "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/zidane.jpg",
        "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/zidane.jpg",
    ], max_dim=1080)
    if zidane_img is not None:
        save_jpg(yolo_dir / "people_scene.jpg", zidane_img)

    messi_img = fetch_image([
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/messi5.jpg",
    ], max_dim=1080)
    if messi_img is not None:
        save_jpg(yolo_dir / "sports_field.jpg", messi_img)

    # 2) Smart Matting samples + scenic background
    mat_dir = SAMPLES_DIR / "smart-matting"
    if zidane_img is not None:
        save_jpg(mat_dir / "portrait_subject.jpg", zidane_img)
    elif bus_img is not None:
        save_jpg(mat_dir / "portrait_subject.jpg", bus_img)

    if messi_img is not None:
        save_jpg(mat_dir / "action_subject.jpg", messi_img)

    # Crisp studio bokeh background for background replacement
    bg = synthesize_rich_landscape(960, 640)
    bg = cv2.GaussianBlur(bg, (15, 15), 4.0)
    save_jpg(mat_dir / "bg_scenic.jpg", bg)

    # 3) Face/Hand static sample (tight front-facing portrait crop for guaranteed 468-pt MediaPipe mesh)
    face_dir = SAMPLES_DIR / "face-hand-3d"
    face_src = zidane_img if zidane_img is not None else cv2.imread(str(yolo_dir / "people_scene.jpg"))
    if face_src is not None:
        zh, zw = face_src.shape[:2]
        # Crop crisp front-facing portrait region (right-center subject) so face occupies ~35% of frame
        x1, x2 = int(zw * 0.40), int(zw * 0.78)
        y1, y2 = int(zh * 0.04), int(zh * 0.78)
        portrait_crop = face_src[y1:y2, x1:x2].copy()
        portrait_crop = cv2.resize(portrait_crop, (640, 720), interpolation=cv2.INTER_CUBIC)
        save_jpg(face_dir / "portrait_face.jpg", portrait_crop)

    # 4) Feature Stitching samples (atomic matched pair — never mix mismatched fallbacks!)
    stitch_dir = SAMPLES_DIR / "feature-stitch"
    pano_src = None
    pano_src2 = None
    for url1, url2 in [
        (
            "https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/stitching/boat1.jpg",
            "https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/stitching/boat2.jpg",
        ),
        (
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/graf1.png",
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/graf3.png",
        ),
    ]:
        img_a = fetch_image([url1], max_dim=1100)
        img_b = fetch_image([url2], max_dim=1100)
        if img_a is not None and img_b is not None:
            pano_src, pano_src2 = img_a, img_b
            break
    if pano_src is not None and pano_src2 is not None:
        save_jpg(stitch_dir / "harbor_left.jpg", pano_src)
        save_jpg(stitch_dir / "harbor_right.jpg", pano_src2)
    else:
        # Cleanly synthesize matched overlapping views from a real fetched harbor/scene photo
        fallback_wide = fetch_image([
            "https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/stitching/boat2.jpg",
            "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/zidane.jpg",
        ], max_dim=1280)
        if fallback_wide is not None:
            fh, fw = fallback_wide.shape[:2]
            split_l = int(fw * 0.64)
            split_r = int(fw * 0.36)
            hl = fallback_wide[:, :split_l].copy()
            hr_raw = fallback_wide[:, split_r:].copy()
            rh, rw = hr_raw.shape[:2]
            sp = np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], dtype=np.float32)
            dp = np.array([[14, 16], [rw - 10, 4], [rw - 12, rh - 6], [10, rh - 18]], dtype=np.float32)
            hr = cv2.warpPerspective(hr_raw, cv2.getPerspectiveTransform(sp, dp), (rw, rh), borderMode=cv2.BORDER_REPLICATE)
            save_jpg(stitch_dir / "harbor_left.jpg", hl)
            save_jpg(stitch_dir / "harbor_right.jpg", hr)
            pano_src = fallback_wide

    # Always also provide a guaranteed ultra-clean overlapping cityscape pair with perspective tilt
    city = synthesize_rich_landscape(1400, 680)
    left_crop = city[:, 0:880].copy()
    right_raw = city[:, 500:1380].copy()
    # Apply subtle realistic camera pan perspective + slight exposure change to right frame
    rh, rw = right_raw.shape[:2]
    s_pts = np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], dtype=np.float32)
    d_pts = np.array([[18, 22], [rw - 12, 4], [rw - 16, rh - 6], [14, rh - 24]], dtype=np.float32)
    Hp = cv2.getPerspectiveTransform(s_pts, d_pts)
    right_crop = cv2.warpPerspective(right_raw, Hp, (rw, rh), borderMode=cv2.BORDER_REPLICATE)
    right_crop = np.clip(right_crop.astype(np.float32) * 0.94 + 5, 0, 255).astype(np.uint8)
    save_jpg(stitch_dir / "skyline_left.jpg", left_crop)
    save_jpg(stitch_dir / "skyline_right.jpg", right_crop)

    # 5) Moire Recapture samples
    moire_dir = SAMPLES_DIR / "moire-detect"
    clean_base = pano_src if pano_src is not None else synthesize_rich_landscape(960, 640)
    # Resize to a crisp working size
    h, w = clean_base.shape[:2]
    scale = min(1.0, 960 / max(h, w))
    clean_base = cv2.resize(clean_base, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    save_jpg(moire_dir / "clean_original.jpg", clean_base)
    save_jpg(moire_dir / "screen_recapture_moire.jpg", apply_realistic_moire(clean_base, freq=0.22, angle_deg=31.0, strength=0.38))

    # Also create a recaptured document screen photo
    doc_img = cv2.imread(str(SAMPLES_DIR / "document-rectify" / "tilted_spec_sheet.jpg"))
    if doc_img is not None:
        save_jpg(moire_dir / "document_recapture_moire.jpg", apply_realistic_moire(doc_img, freq=0.19, angle_deg=64.0, strength=0.34))

    # 6) Quality & Low-light Enhancement samples
    qual_dir = SAMPLES_DIR / "quality-enhance"
    save_jpg(qual_dir / "sharp_reference.jpg", clean_base)
    # Realistic low-light underexposed photo (gamma darkening + slight shadow noise)
    rng = np.random.default_rng(99)
    low = np.power(clean_base.astype(np.float32) / 255.0, 2.75) * 215.0
    low = np.clip(low + rng.normal(0, 3.2, low.shape), 0, 255).astype(np.uint8)
    save_jpg(qual_dir / "lowlight_underexposed.jpg", low)
    # Motion + defocus blurry sample
    ksize = 15
    k_motion = np.zeros((ksize, ksize), dtype=np.float32)
    k_motion[ksize // 2, :] = 1.0 / ksize
    blurry = cv2.filter2D(clean_base, -1, k_motion)
    blurry = cv2.GaussianBlur(blurry, (7, 7), 1.8)
    save_jpg(qual_dir / "motion_defocus_blur.jpg", blurry)


# ---------------------------------------------------------------------------
# 3. Industrial AOI Defect Inspection samples (PCB + Precision Metal Part)
# ---------------------------------------------------------------------------
def _draw_pcb_board(w: int = 900, h: int = 620) -> np.ndarray:
    img = np.full((h, w, 3), (38, 92, 34), dtype=np.uint8)  # Classic solder mask green
    # Board border & copper ground ring
    cv2.rectangle(img, (24, 24), (w - 24, h - 24), (58, 132, 52), 4)
    cv2.rectangle(img, (34, 34), (w - 34, h - 34), (48, 112, 44), 2)

    # Corner mounting holes (gold ring + dark hole)
    for cx, cy in [(62, 62), (w - 62, 62), (62, h - 62), (w - 62, h - 62)]:
        cv2.circle(img, (cx, cy), 22, (72, 185, 220), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 12, (24, 28, 30), -1, cv2.LINE_AA)

    # Copper traces bus
    trace_color = (62, 152, 70)
    for i in range(10):
        y = 140 + i * 28
        cv2.line(img, (110, y), (330, y), trace_color, 4, cv2.LINE_AA)
        cv2.line(img, (330, y), (370, y + 18), trace_color, 4, cv2.LINE_AA)
        cv2.line(img, (540, y), (770, y), trace_color, 4, cv2.LINE_AA)

    # Central QFP IC chip
    ic_x1, ic_y1, ic_x2, ic_y2 = 365, 165, 545, 345
    # Pins
    for p in range(10):
        py = ic_y1 + 14 + p * 17
        cv2.rectangle(img, (ic_x1 - 24, py), (ic_x1, py + 7), (195, 205, 212), -1)
        cv2.rectangle(img, (ic_x2, py), (ic_x2 + 24, py + 7), (195, 205, 212), -1)
        px = ic_x1 + 14 + p * 17
        cv2.rectangle(img, (px, ic_y1 - 24), (px + 7, ic_y1), (195, 205, 212), -1)
        cv2.rectangle(img, (px, ic_y2), (px + 7, ic_y2 + 24), (195, 205, 212), -1)

    cv2.rectangle(img, (ic_x1, ic_y1), (ic_x2, ic_y2), (34, 36, 42), -1)
    cv2.rectangle(img, (ic_x1, ic_y1), (ic_x2, ic_y2), (95, 102, 112), 2)
    cv2.circle(img, (ic_x1 + 20, ic_y1 + 20), 6, (175, 180, 188), -1, cv2.LINE_AA)
    cv2.putText(img, "VL-DSP900", (ic_x1 + 28, ic_y1 + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (215, 220, 225), 2, cv2.LINE_AA)
    cv2.putText(img, "2612-REV4", (ic_x1 + 36, ic_y1 + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (165, 172, 180), 1, cv2.LINE_AA)

    # Gold solder pad array (left & right headers)
    for row in range(6):
        py = 135 + row * 48
        for px in [115, 160, 735, 780]:
            cv2.circle(img, (px, py), 13, (68, 190, 230), -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), 5, (30, 35, 32), -1, cv2.LINE_AA)

    # SMD Capacitors & Resistors at bottom
    for idx in range(7):
        rx = 160 + idx * 88
        ry = 468
        cv2.rectangle(img, (rx, ry), (rx + 46, ry + 22), (195, 202, 210), -1)
        cv2.rectangle(img, (rx + 9, ry + 2), (rx + 37, ry + 20), (45, 72, 138), -1)
        cv2.putText(img, f"R{idx + 1}", (rx + 12, ry - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 235), 1, cv2.LINE_AA)

    # Silkscreen title
    cv2.putText(img, "VISIONLAB AOI-PCB-01 GOLDEN", (245, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 242, 235), 2, cv2.LINE_AA)
    return img


def build_defect_samples() -> None:
    out_dir = SAMPLES_DIR / "defect-inspect"
    out_dir.mkdir(parents=True, exist_ok=True)

    golden = _draw_pcb_board()
    defect = golden.copy()

    # Inject 4 realistic industrial defects:
    # 1. Deep diagonal scratch across upper-right copper traces
    cv2.line(defect, (585, 155), (695, 245), (210, 218, 225), 5, cv2.LINE_AA)
    cv2.line(defect, (588, 158), (698, 248), (45, 50, 52), 2, cv2.LINE_AA)
    # 2. Missing gold solder pad on left header (row 3)
    cv2.circle(defect, (160, 135 + 3 * 48), 16, (38, 92, 34), -1, cv2.LINE_AA)
    # 3. Missing SMD resistor R5
    rx5 = 160 + 4 * 88
    cv2.rectangle(defect, (rx5 + 7, 468), (rx5 + 39, 490), (38, 92, 34), -1)
    # 4. Dark flux / burn stain near bottom-left
    cv2.circle(defect, (265, 365), 20, (22, 28, 34), -1, cv2.LINE_AA)
    cv2.circle(defect, (278, 376), 13, (30, 38, 46), -1, cv2.LINE_AA)

    # Apply realistic conveyor misalignment (rotation + translation) & mild lighting shift
    h, w = defect.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 2.8, 0.99)
    M[0, 2] += 14.0
    M[1, 2] -= 10.0
    defect_misaligned = cv2.warpAffine(defect, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(22, 26, 28))
    defect_misaligned = np.clip(defect_misaligned.astype(np.float32) * 1.06 + 4.0, 0, 255).astype(np.uint8)

    save_jpg(out_dir / "pcb_golden.jpg", golden)
    save_jpg(out_dir / "pcb_defect.jpg", defect_misaligned)

    # Second industrial sample: Precision CNC aluminum flange (PASS vs NG)
    flange = np.full((600, 800, 3), (30, 34, 40), dtype=np.uint8)
    cx, cy = 400, 300
    cv2.circle(flange, (cx, cy), 225, (182, 188, 196), -1, cv2.LINE_AA)
    cv2.circle(flange, (cx, cy), 225, (125, 132, 140), 4, cv2.LINE_AA)
    cv2.circle(flange, (cx, cy), 145, (162, 168, 176), 3, cv2.LINE_AA)
    cv2.circle(flange, (cx, cy), 72, (30, 34, 40), -1, cv2.LINE_AA)
    cv2.circle(flange, (cx, cy), 72, (110, 118, 126), 3, cv2.LINE_AA)
    for k in range(8):
        ang = k * (math.pi / 4.0)
        bx = int(cx + 178 * math.cos(ang))
        by = int(cy + 178 * math.sin(ang))
        cv2.circle(flange, (bx, by), 18, (30, 34, 40), -1, cv2.LINE_AA)
        cv2.circle(flange, (bx, by), 22, (130, 138, 145), 2, cv2.LINE_AA)
    cv2.putText(flange, "CNC-FLANGE-8H", (305, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (65, 72, 82), 2, cv2.LINE_AA)

    flange_ng = flange.copy()
    # Defect 1: Edge chip/notch
    cv2.circle(flange_ng, (592, 195), 22, (30, 34, 40), -1, cv2.LINE_AA)
    # Defect 2: Surface gouge scratch
    cv2.line(flange_ng, (255, 325), (345, 395), (52, 56, 62), 6, cv2.LINE_AA)
    M2 = cv2.getRotationMatrix2D((cx, cy), -2.2, 1.0)
    M2[0, 2] -= 10.0
    M2[1, 2] += 8.0
    flange_ng = cv2.warpAffine(flange_ng, M2, (800, 600), flags=cv2.INTER_CUBIC, borderValue=(30, 34, 40))

    save_jpg(out_dir / "flange_golden.jpg", flange)
    save_jpg(out_dir / "flange_defect.jpg", flange_ng)


# ---------------------------------------------------------------------------
# 4. Optical Flow synthetic textured motion pair
# ---------------------------------------------------------------------------
def _render_motion_frame(t: float) -> np.ndarray:
    w, h = 760, 480
    img = np.full((h, w, 3), (28, 34, 44), dtype=np.uint8)
    # Subtle static textured grid background
    for x in range(0, w, 40):
        cv2.line(img, (x, 0), (x, h), (40, 48, 60), 1)
    for y in range(0, h, 40):
        cv2.line(img, (0, y), (w, y), (40, 48, 60), 1)

    # 1. Rotating textured turbine wheel on left (produces rainbow circular HSV flow!)
    cx, cy, r = 220, 240, 125
    cv2.circle(img, (cx, cy), r, (78, 92, 112), -1, cv2.LINE_AA)
    for i in range(12):
        ang = t * 0.12 + i * (2 * math.pi / 12)
        x1 = int(cx + 25 * math.cos(ang))
        y1 = int(cy + 25 * math.sin(ang))
        x2 = int(cx + (r - 8) * math.cos(ang))
        y2 = int(cy + (r - 8) * math.sin(ang))
        cv2.line(img, (x1, y1), (x2, y2), (210, 225, 240), 6, cv2.LINE_AA)
        px = int(cx + (r - 28) * math.cos(ang + 0.14))
        py = int(cy + (r - 28) * math.sin(ang + 0.14))
        cv2.circle(img, (px, py), 10, (55, 190, 235), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 28, (35, 42, 55), -1, cv2.LINE_AA)

    # 2. Translating patterned shuttle moving right-up
    bx = int(430 + t * 14)
    by = int(130 - t * 6)
    cv2.rectangle(img, (bx, by), (bx + 150, by + 85), (45, 140, 195), -1)
    for gx in range(bx + 15, bx + 140, 24):
        for gy in range(by + 15, by + 75, 24):
            cv2.rectangle(img, (gx, gy), (gx + 12, gy + 12), (235, 245, 255), -1)

    # 3. Translating patterned shuttle moving left-down
    cx2 = int(560 - t * 16)
    cy2 = int(310 + t * 5)
    cv2.rectangle(img, (cx2, cy2), (cx2 + 140, cy2 + 82), (62, 168, 118), -1)
    for gx in range(cx2 + 16, cx2 + 130, 24):
        for gy in range(cy2 + 16, cy2 + 72, 24):
            cv2.circle(img, (gx + 5, gy + 5), 6, (240, 248, 240), -1, cv2.LINE_AA)

    return img


def build_optical_flow_samples() -> None:
    out_dir = SAMPLES_DIR / "optical-flow"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_jpg(out_dir / "motion_frame_t0.jpg", _render_motion_frame(0.0))
    save_jpg(out_dir / "motion_frame_t1.jpg", _render_motion_frame(1.0))


def main() -> None:
    print("Building VisionLab sample assets...")
    build_document_samples()
    build_natural_and_moire_samples()
    build_defect_samples()
    build_optical_flow_samples()
    count = len(list(SAMPLES_DIR.rglob("*.jpg")))
    print(f"Sample preparation complete: {count} images ready under {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
