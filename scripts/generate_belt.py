import json
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "assets" / "datasets"
VERIFIED_DIR = ROOT / "assets" / "sprites_verified"
BIN_PATH = ROOT / "assets" / "frames_4cam.bin"
PT_PATH = ROOT / "models" / "yolov8n.pt"

COCO128_SEG_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128-seg.zip"
TRASHNET_URL = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"

NUM_CAMS = 4
NUM_FRAMES = 120
WIDTH = 1280
HEIGHT = 720
CHANNELS = 3
MAGIC = 0x57535434  # "WST4"

VALID_COCO_IDS = {
    39: "PET_PLASTIC",
    40: "GLASS",
    41: "PP5_CUP",
    73: "CARDBOARD",
    42: "METAL",
    43: "METAL",
    44: "METAL",
    76: "METAL",
    67: "E_WASTE",
}

TRASHNET_MAP = {
    "plastic": (39, "PET_PLASTIC"),
    "glass": (40, "GLASS"),
    "cardboard": (73, "CARDBOARD"),
    "metal": (41, "METAL"),
}


def download_and_extract(url: str, zip_path: Path, extract_dir: Path) -> None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        print(f"[DL] Downloading {url} -> {zip_path.name}...")
        urllib.request.urlretrieve(url, str(zip_path))
    if not extract_dir.exists():
        print(f"[ZIP] Extracting {zip_path.name}...")
        with zipfile.ZipFile(str(zip_path), "r") as zf:
            zf.extractall(str(extract_dir))


def make_dark_belt_tile(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # #1E2229 -> RGB(30, 34, 41) -> BGR(41, 34, 30)
    base = np.array([41, 34, 30], dtype=np.int16)
    noise = rng.integers(-5, 6, size=(h, w, 1), dtype=np.int16)
    belt = np.clip(base + noise, 18, 58).astype(np.uint8)

    # Subtle vertical conveyor ribs every 160 px (scroll horizontally with belt motion)
    for x in range(0, w, 160):
        cv2.line(belt, (x, 24), (x, h - 25), (52, 45, 40), 2)
        cv2.line(belt, (x + 2, 24), (x + 2, h - 25), (30, 25, 22), 1)

    # Subtle longitudinal belt guide seams
    for y_seam in (240, 480):
        cv2.line(belt, (0, y_seam), (w - 1, y_seam), (33, 28, 24), 1)

    # Top & bottom steel side rails
    cv2.rectangle(belt, (0, 0), (w, 22), (56, 52, 48), -1)
    cv2.rectangle(belt, (0, h - 22), (w, h), (56, 52, 48), -1)
    cv2.line(belt, (0, 22), (w, 22), (76, 72, 68), 2)
    cv2.line(belt, (0, h - 22), (w, h - 22), (76, 72, 68), 2)
    return belt


def composite_sprite(canvas: np.ndarray, sprite_rgba: np.ndarray, cx: int, cy: int) -> None:
    sh, sw = sprite_rgba.shape[:2]
    x0 = cx - sw // 2
    y0 = cy - sh // 2
    x1 = x0 + sw
    y1 = y0 + sh

    cx0 = max(0, x0)
    cy0 = max(0, y0)
    cx1 = min(canvas.shape[1], x1)
    cy1 = min(canvas.shape[0], y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return

    sx0 = cx0 - x0
    sy0 = cy0 - y0
    sx1 = sx0 + (cx1 - cx0)
    sy1 = sy0 + (cy1 - cy0)

    a = sprite_rgba[sy0:sy1, sx0:sx1, 3:4].astype(np.float32) / 255.0

    # Soft drop shadow shifted (+5, +6)
    sh_x0 = max(0, x0 + 5)
    sh_y0 = max(0, y0 + 6)
    sh_x1 = min(canvas.shape[1], x1 + 5)
    sh_y1 = min(canvas.shape[0], y1 + 6)
    if sh_x0 < sh_x1 and sh_y0 < sh_y1:
        ssx0 = sh_x0 - (x0 + 5)
        ssy0 = sh_y0 - (y0 + 6)
        ssx1 = ssx0 + (sh_x1 - sh_x0)
        ssy1 = ssy0 + (sh_y1 - sh_y0)
        sa = (sprite_rgba[ssy0:ssy1, ssx0:ssx1, 3:4].astype(np.float32) / 255.0) * 0.35
        s_roi = canvas[sh_y0:sh_y1, sh_x0:sh_x1].astype(np.float32)
        canvas[sh_y0:sh_y1, sh_x0:sh_x1] = np.clip(s_roi * (1.0 - sa), 0, 255).astype(np.uint8)

    roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    fg = sprite_rgba[sy0:sy1, sx0:sx1, :3].astype(np.float32)
    canvas[cy0:cy1, cx0:cx1] = np.clip(fg * a + roi * (1.0 - a), 0, 255).astype(np.uint8)


def resize_sprite(rgba: np.ndarray, target_size: int = 185) -> np.ndarray:
    h, w = rgba.shape[:2]
    scale = target_size / max(h, w)
    nw, nh = max(24, int(round(w * scale))), max(24, int(round(h * scale)))
    return cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA)


def verify_on_dark_belt(model: YOLO, rgba: np.ndarray, expected_waste: str, dark_belt: np.ndarray) -> float:
    test_frame = dark_belt.copy()
    composite_sprite(test_frame, rgba, WIDTH // 2, HEIGHT // 2)
    res = model.predict(test_frame, imgsz=640, conf=0.55, verbose=False)[0]
    if res.boxes is None:
        return 0.0
    best = 0.0
    for box in res.boxes:
        cls_id = int(box.cls)
        conf = float(box.conf)
        if VALID_COCO_IDS.get(cls_id) == expected_waste and conf > best:
            best = conf
    return best


def extract_coco128_seg_sprites(model: YOLO, dark_belt: np.ndarray):
    extract_dir = DATASETS_DIR / "coco128-seg"
    download_and_extract(COCO128_SEG_URL, DATASETS_DIR / "coco128-seg.zip", extract_dir)

    label_files = sorted(extract_dir.rglob("labels/**/*.txt"))
    verified = []
    per_class_count = {}

    for lbl_path in label_files:
        img_name = lbl_path.stem + ".jpg"
        img_matches = list(extract_dir.rglob(f"images/**/{img_name}"))
        if not img_matches:
            continue
        img = cv2.imread(str(img_matches[0]))
        if img is None:
            continue
        ih, iw = img.shape[:2]

        for line_idx, line in enumerate(lbl_path.read_text().splitlines()):
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            cls_id = int(parts[0])
            waste_cls = VALID_COCO_IDS.get(cls_id)
            if waste_cls is None:
                continue
            if per_class_count.get(waste_cls, 0) >= 3:
                continue

            coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
            pts = np.stack([coords[:, 0] * iw, coords[:, 1] * ih], axis=1).astype(np.int32)
            x, y, bw, bh = cv2.boundingRect(pts)

            # Filter low-res or edge-clipped masks
            if max(bw, bh) < 60:
                continue
            if x <= 2 or y <= 2 or (x + bw) >= (iw - 2) or (y + bh) >= (ih - 2):
                continue

            mask = np.zeros((ih, iw), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.erode(mask, kernel, iterations=1)
            mask = cv2.GaussianBlur(mask, (3, 3), 0.8)

            crop_bgr = img[y : y + bh, x : x + bw]
            crop_a = mask[y : y + bh, x : x + bw]
            rgba = np.dstack([crop_bgr, crop_a])
            rgba = resize_sprite(rgba, target_size=185)

            conf = verify_on_dark_belt(model, rgba, waste_cls, dark_belt)
            if conf >= 0.55:
                per_class_count[waste_cls] = per_class_count.get(waste_cls, 0) + 1
                fname = f"{waste_cls.lower()}_{per_class_count[waste_cls]}.png"
                cv2.imwrite(str(VERIFIED_DIR / fname), rgba)
                verified.append({
                    "class": waste_cls,
                    "coco_id": cls_id,
                    "source_file": f"coco128-seg/{img_name}#obj{line_idx}",
                    "sprite_file": fname,
                    "verified_conf": round(conf, 4),
                    "rgba": rgba,
                })
                print(f"[SPRITE OK] {fname} ({waste_cls}) from {img_name} -> conf={conf:.3f}")

    return verified


def extract_trashnet_fallback(model: YOLO, dark_belt: np.ndarray, verified: list):
    existing_classes = {v["class"] for v in verified}
    extract_dir = DATASETS_DIR / "trashnet"
    download_and_extract(TRASHNET_URL, DATASETS_DIR / "trashnet.zip", extract_dir)

    for folder_name, (coco_id, waste_cls) in TRASHNET_MAP.items():
        if waste_cls in existing_classes:
            continue
        imgs = sorted(extract_dir.rglob(f"{folder_name}/*.jpg"))[:30]
        for img_path in imgs:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            x, y, bw, bh = cv2.boundingRect(cnt)
            if max(bw, bh) < 60:
                continue
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
            mask = cv2.GaussianBlur(mask, (3, 3), 0.8)
            rgba = np.dstack([img[y : y + bh, x : x + bw], mask[y : y + bh, x : x + bw]])
            rgba = resize_sprite(rgba, target_size=185)

            conf = verify_on_dark_belt(model, rgba, waste_cls, dark_belt)
            if conf >= 0.55:
                fname = f"{waste_cls.lower()}_tn.png"
                cv2.imwrite(str(VERIFIED_DIR / fname), rgba)
                verified.append({
                    "class": waste_cls,
                    "coco_id": coco_id,
                    "source_file": f"trashnet/{folder_name}/{img_path.name}",
                    "sprite_file": fname,
                    "verified_conf": round(conf, 4),
                    "rgba": rgba,
                })
                existing_classes.add(waste_cls)
                print(f"[TRASHNET OK] {fname} ({waste_cls}) -> conf={conf:.3f}")
                break
    return verified


def main() -> None:
    VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(PT_PATH))
    dark_belt_ref = make_dark_belt_tile(WIDTH, HEIGHT, seed=99)

    verified = extract_coco128_seg_sprites(model, dark_belt_ref)
    distinct_classes = {v["class"] for v in verified}
    if len(distinct_classes) < 4:
        print(f"[INFO] Only {len(distinct_classes)} classes from coco128-seg; running TrashNet fallback...")
        verified = extract_trashnet_fallback(model, dark_belt_ref, verified)
        distinct_classes = {v["class"] for v in verified}

    if not verified:
        print("[ERROR] Zero verified real sprites extracted!", file=sys.stderr)
        sys.exit(1)

    manifest = [{k: v for k, v in item.items() if k != "rgba"} for item in verified]
    (VERIFIED_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[MANIFEST] Saved {len(manifest)} verified sprites across {len(distinct_classes)} classes: {sorted(distinct_classes)}")

    # 2.0 m/s at 60 FPS with 600 px/m = 20 px/frame
    vx_px_per_frame = 20
    # Strictly inside [115, 605] so top/bottom edges never clip (sprite half-height <= 93 px)
    lanes_y = [165, 360, 555]

    BIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<6I", MAGIC, NUM_CAMS, NUM_FRAMES, WIDTH, HEIGHT, CHANNELS)

    sample_frames = []
    with open(BIN_PATH, "wb") as f:
        f.write(header)
        for cam in range(NUM_CAMS):
            rng = np.random.default_rng(1000 + cam)
            belt_tile = make_dark_belt_tile(WIDTH, HEIGHT, seed=200 + cam)

            # 22 well-spaced items along a 3600 px loop (~7-8 visible per frame)
            loop_len = 3600
            items = []
            for idx in range(22):
                sp = verified[(idx + cam * 3) % len(verified)]
                x_init = (idx * 164 + int(rng.integers(-12, 13))) % loop_len
                y_lane = lanes_y[idx % len(lanes_y)] + int(rng.integers(-20, 21))
                y_lane = max(115, min(605, y_lane))
                items.append((sp["rgba"], x_init, y_lane))

            for t in range(NUM_FRAMES):
                shift = (t * vx_px_per_frame) % WIDTH
                frame = np.roll(belt_tile, shift=shift, axis=1).copy()

                for sp_rgba, x_init, y_lane in items:
                    x_pos = (x_init + t * vx_px_per_frame) % loop_len
                    if -110 <= x_pos <= WIDTH + 110:
                        composite_sprite(frame, sp_rgba, int(x_pos), int(y_lane))

                f.write(frame.tobytes())
                if cam == 0 and t == 15:
                    cv2.imwrite(str(ROOT / "assets" / "preview_cam0.png"), frame)
                if t % 15 == 5:
                    sample_frames.append(frame)

    print(f"[BELT] Wrote {BIN_PATH} ({BIN_PATH.stat().st_size / (1024**3):.3f} GiB)")

    # Verify average >= 4.0 detections per frame across all 4 cameras
    total_valid = 0
    for frame in sample_frames:
        res = model.predict(frame, imgsz=640, conf=0.35, verbose=False)[0]
        cls_ids = res.boxes.cls.cpu().numpy().astype(int).tolist() if res.boxes is not None else []
        valid = [c for c in cls_ids if c in VALID_COCO_IDS]
        total_valid += len(valid)

    avg_det = total_valid / max(1, len(sample_frames))
    print(f"[VERIFY] Sampled {len(sample_frames)} frames -> avg valid waste detections = {avg_det:.2f} (required >= 4.00)")
    if avg_det < 4.0:
        print("[ERROR] Average valid waste detections < 4.00!", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
