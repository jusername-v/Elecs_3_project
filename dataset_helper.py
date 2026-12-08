"""Dataset capture, annotation verification, and RRL-aligned augmentation utility.

Supports:
  1. Webcam image capture per object class (`capture`)
  2. Pascal VOC XML / COCO JSON annotation verification (`verify`)
  3. 80/10/10 train/val/test split + RRL robustness augmentations (`prepare`):
     - Dim-light & brightness/gamma variations (Li, 2026)
     - Random scaling / zoom-crops
     - Horizontal flips
     - Partial occlusion cutouts (Li, 2026; Cong & Phuong, 2025)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import stat
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import (
    BASE_DIR,
    BUILTIN_CAMERA_KEYWORDS,
    CLASS_FORCE_MAP,
    IMAGE_EXTS,
    TARGET_CLASSES,
    TRAIN_VAL_TEST_SPLIT,
    canonicalize_label,
)


@dataclass
class BBoxAnnotation:
    """Single bounding box annotation in pixel coordinates."""

    label: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    def clip(self, width: int, height: int) -> Optional["BBoxAnnotation"]:
        """Clips coordinates to image bounds and returns None if box collapses."""
        x1 = max(0, min(width - 1, int(round(self.xmin))))
        y1 = max(0, min(height - 1, int(round(self.ymin))))
        x2 = max(0, min(width, int(round(self.xmax))))
        y2 = max(0, min(height, int(round(self.ymax))))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return BBoxAnnotation(self.label, x1, y1, x2, y2)


def estimate_primary_bbox(image: np.ndarray) -> Tuple[int, int, int, int]:
    """Estimates the foreground object bounding box via Lab border distance + Canny."""
    h, w = image.shape[:2]
    scale = min(1.0, 320.0 / max(h, w))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = max(4, min(sw, sh) // 20)
    border_px = np.concatenate(
        [
            lab[:border, :, :].reshape(-1, 3),
            lab[-border:, :, :].reshape(-1, 3),
            lab[:, :border, :].reshape(-1, 3),
            lab[:, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_px, axis=0)
    bg_mad = np.median(np.abs(border_px - bg_median), axis=0) + 4.0
    norm_dist = np.linalg.norm((lab - bg_median) / bg_mad, axis=2)
    ab_dist = np.linalg.norm(lab[:, :, 1:3] - bg_median[1:3], axis=2)

    yy, xx = np.ogrid[:sh, :sw]
    cx, cy = sw / 2.0, sh / 2.0
    radial = np.sqrt(((xx - cx) / (sw * 0.55)) ** 2 + ((yy - cy) / (sh * 0.55)) ** 2)
    center_prior = np.clip(1.15 - 0.35 * radial, 0.55, 1.15)
    score_map = (norm_dist * 8.0 + ab_dist * 1.8) * center_prior

    sal_u8 = cv2.GaussianBlur(np.clip(score_map, 0, 255).astype(np.uint8), (5, 5), 0)
    otsu_val, sal_mask = cv2.threshold(sal_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_val < 22:
        _, sal_mask = cv2.threshold(sal_u8, 22, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    sal_mask = cv2.morphologyEx(sal_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    sal_mask = cv2.morphologyEx(sal_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    blurred = cv2.GaussianBlur(small, (5, 5), 0)
    edges = np.maximum(
        cv2.Canny(blurred[:, :, 0], 30, 100),
        np.maximum(cv2.Canny(blurred[:, :, 1], 30, 100), cv2.Canny(blurred[:, :, 2], 30, 100)),
    )
    edge_mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    def best_rect(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area_total = float(sw * sh)
        best_score = -1.0
        chosen: Optional[Tuple[int, int, int, int]] = None
        for cnt in contours:
            area = cv2.contourArea(cnt)
            ratio = area / area_total
            if ratio < 0.015 or ratio > 0.96:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            rcx, rcy = x + bw / 2.0, y + bh / 2.0
            dist_norm = float(np.hypot((rcx - cx) / sw, (rcy - cy) / sh))
            score = area * max(0.2, 1.25 - dist_norm)
            if score > best_score:
                best_score = score
                chosen = (x, y, bw, bh)
        return chosen

    rect = best_rect(sal_mask) or best_rect(edge_mask)
    if rect is None:
        return int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)

    x, y, bw, bh = rect
    inv_x, inv_y = w / float(sw), h / float(sh)
    ox, oy = int(x * inv_x), int(y * inv_y)
    obw, obh = int(bw * inv_x), int(bh * inv_y)
    pad_x, pad_y = int(obw * 0.04), int(obh * 0.04)
    return (
        max(1, ox - pad_x),
        max(1, oy - pad_y),
        min(w - 1, ox + obw + pad_x),
        min(h - 1, oy + obh + pad_y),
    )


def read_pascal_voc_xml(xml_path: Path) -> Tuple[Optional[str], List[BBoxAnnotation]]:
    """Parses a Pascal VOC XML file and canonicalizes its object class names."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    filename_el = root.find("filename")
    filename = filename_el.text.strip() if filename_el is not None and filename_el.text else None

    boxes: List[BBoxAnnotation] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        bnd = obj.find("bndbox")
        if name_el is None or not name_el.text or bnd is None:
            continue
        canonical = canonicalize_label(name_el.text)
        if canonical is None:
            continue
        try:
            xmin = int(round(float(bnd.findtext("xmin", "0"))))
            ymin = int(round(float(bnd.findtext("ymin", "0"))))
            xmax = int(round(float(bnd.findtext("xmax", "0"))))
            ymax = int(round(float(bnd.findtext("ymax", "0"))))
        except ValueError:
            continue
        boxes.append(BBoxAnnotation(canonical, xmin, ymin, xmax, ymax))
    return filename, boxes


def write_pascal_voc_xml(
    xml_path: Path,
    image_filename: str,
    width: int,
    height: int,
    boxes: Sequence[BBoxAnnotation],
) -> None:
    """Writes a standard Pascal VOC XML annotation file."""
    ann = ET.Element("annotation")
    ET.SubElement(ann, "folder").text = "images"
    ET.SubElement(ann, "filename").text = image_filename

    size_el = ET.SubElement(ann, "size")
    ET.SubElement(size_el, "width").text = str(width)
    ET.SubElement(size_el, "height").text = str(height)
    ET.SubElement(size_el, "depth").text = "3"
    ET.SubElement(ann, "segmented").text = "0"

    for box in boxes:
        obj = ET.SubElement(ann, "object")
        ET.SubElement(obj, "name").text = box.label
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        bnd = ET.SubElement(obj, "bndbox")
        ET.SubElement(bnd, "xmin").text = str(box.xmin)
        ET.SubElement(bnd, "ymin").text = str(box.ymin)
        ET.SubElement(bnd, "xmax").text = str(box.xmax)
        ET.SubElement(bnd, "ymax").text = str(box.ymax)

    tree = ET.ElementTree(ann)
    ET.indent(tree, space="  ")
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def apply_brightness_and_dim_light(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Applies dim-light or bright-light gamma/exposure shift (Li, 2026)."""
    mode = rng.choice(["dim", "dim", "bright", "contrast"])
    if mode == "dim":
        gamma = rng.uniform(1.45, 2.35)  # Gamma > 1 darkens image (dim-light simulation)
        gain = rng.uniform(0.65, 0.90)
    elif mode == "bright":
        gamma = rng.uniform(0.65, 0.90)
        gain = rng.uniform(1.05, 1.25)
    else:
        gamma = rng.uniform(0.90, 1.15)
        gain = rng.uniform(0.85, 1.20)

    inv_gamma = 1.0 / gamma
    lut = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.float32)
    lut = np.clip(lut * gain, 0, 255).astype(np.uint8)
    out = cv2.LUT(image, lut)

    if mode == "dim" and rng.random() < 0.6:
        noise = np.random.default_rng(rng.randint(0, 10_000_000)).normal(0, 5.5, out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def apply_horizontal_flip(
    image: np.ndarray, boxes: Sequence[BBoxAnnotation]
) -> Tuple[np.ndarray, List[BBoxAnnotation]]:
    """Horizontally flips the image and mirrors bounding boxes."""
    _, w = image.shape[:2]
    flipped = cv2.flip(image, 1)
    out_boxes = [BBoxAnnotation(b.label, w - b.xmax, b.ymin, w - b.xmin, b.ymax) for b in boxes]
    return flipped, out_boxes


def apply_random_scale_crop(
    image: np.ndarray, boxes: Sequence[BBoxAnnotation], rng: random.Random
) -> Tuple[np.ndarray, List[BBoxAnnotation]]:
    """Randomly zooms/scales around all boxes without cutting out target objects."""
    h, w = image.shape[:2]
    if not boxes:
        return image, list(boxes)

    min_x = min(b.xmin for b in boxes)
    min_y = min(b.ymin for b in boxes)
    max_x = max(b.xmax for b in boxes)
    max_y = max(b.ymax for b in boxes)

    pad_left = int(min_x * rng.uniform(0.05, 0.55))
    pad_top = int(min_y * rng.uniform(0.05, 0.55))
    pad_right = int((w - max_x) * rng.uniform(0.05, 0.55))
    pad_bottom = int((h - max_y) * rng.uniform(0.05, 0.55))

    x1, y1 = max(0, pad_left), max(0, pad_top)
    x2, y2 = min(w, w - pad_right), min(h, h - pad_bottom)
    if x2 - x1 < 32 or y2 - y1 < 32:
        return image, list(boxes)

    cropped = image[y1:y2, x1:x2]
    ch, cw = cropped.shape[:2]
    resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    sx, sy = w / float(cw), h / float(ch)

    scaled_boxes: List[BBoxAnnotation] = []
    for b in boxes:
        nb = BBoxAnnotation(
            b.label,
            int(round((b.xmin - x1) * sx)),
            int(round((b.ymin - y1) * sy)),
            int(round((b.xmax - x1) * sx)),
            int(round((b.ymax - y1) * sy)),
        ).clip(w, h)
        if nb is not None:
            scaled_boxes.append(nb)
    return resized, scaled_boxes


def apply_partial_occlusion(
    image: np.ndarray, boxes: Sequence[BBoxAnnotation], rng: random.Random
) -> np.ndarray:
    """Applies partial occlusion cutout (12-25% of target box) per Li (2026)."""
    out = image.copy()
    h, w = out.shape[:2]
    for b in boxes:
        bw = max(10, b.xmax - b.xmin)
        bh = max(10, b.ymax - b.ymin)
        occ_w = max(8, int(bw * rng.uniform(0.20, 0.38)))
        occ_h = max(8, int(bh * rng.uniform(0.20, 0.38)))
        ox = rng.randint(max(0, b.xmin - occ_w // 3), max(0, min(w - occ_w, b.xmax - occ_w // 2)))
        oy = rng.randint(max(0, b.ymin - occ_h // 3), max(0, min(h - occ_h, b.ymax - occ_h // 2)))
        fill_val = rng.randint(15, 70) if rng.random() < 0.7 else rng.randint(140, 210)
        out[oy : oy + occ_h, ox : ox + occ_w] = fill_val
    return out


def apply_random_rotation(
    image: np.ndarray, boxes: Sequence[BBoxAnnotation], rng: random.Random, max_deg: float = 22.0
) -> Tuple[np.ndarray, List[BBoxAnnotation]]:
    """Rotates image and transforms all 4 bounding-box corners without clipping objects."""
    h, w = image.shape[:2]
    angle = rng.uniform(-max_deg, max_deg)
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    rot_boxes: List[BBoxAnnotation] = []
    for b in boxes:
        corners = np.array(
            [[b.xmin, b.ymin, 1.0], [b.xmax, b.ymin, 1.0], [b.xmax, b.ymax, 1.0], [b.xmin, b.ymax, 1.0]],
            dtype=np.float32,
        )
        transformed = (mat @ corners.T).T
        nb = BBoxAnnotation(
            b.label,
            int(round(float(transformed[:, 0].min()))),
            int(round(float(transformed[:, 1].min()))),
            int(round(float(transformed[:, 0].max()))),
            int(round(float(transformed[:, 1].max()))),
        ).clip(w, h)
        if nb is not None:
            rot_boxes.append(nb)
    return rotated, rot_boxes


def augment_sample(
    image: np.ndarray, boxes: Sequence[BBoxAnnotation], aug_idx: int, rng: random.Random
) -> Tuple[np.ndarray, List[BBoxAnnotation]]:
    """Generates one RRL-aligned augmented variant of an image and its bounding boxes."""
    aug_img = image.copy()
    aug_boxes = list(boxes)

    if aug_idx % 2 == 1 or rng.random() < 0.5:
        aug_img, aug_boxes = apply_horizontal_flip(aug_img, aug_boxes)
    if rng.random() < 0.65:
        aug_img, aug_boxes = apply_random_rotation(aug_img, aug_boxes, rng)
    if rng.random() < 0.75:
        aug_img, aug_boxes = apply_random_scale_crop(aug_img, aug_boxes, rng)
    if rng.random() < 0.85:
        aug_img = apply_brightness_and_dim_light(aug_img, rng)
    if aug_idx % 3 == 0 or rng.random() < 0.40:
        aug_img = apply_partial_occlusion(aug_img, aug_boxes, rng)

    h, w = aug_img.shape[:2]
    valid_boxes = [b for b in (box.clip(w, h) for box in aug_boxes) if b is not None]
    return aug_img, valid_boxes


def collect_source_samples(source_dir: Path) -> List[Tuple[Path, List[BBoxAnnotation]]]:
    """Loads samples from XML+image pairs and any unlabeled images in class subfolders."""
    samples: List[Tuple[Path, List[BBoxAnnotation]]] = []
    seen_images: set[Path] = set()

    # 1. Load any existing Pascal VOC XML annotations (flat or images/+Annotations/)
    xml_files = sorted(source_dir.rglob("*.xml"))
    if xml_files:
        image_lookup = {
            p.stem: p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        }
        for xml_path in xml_files:
            filename, boxes = read_pascal_voc_xml(xml_path)
            if not boxes:
                continue
            img_path = None
            if filename:
                candidate = xml_path.parent / filename
                if candidate.exists():
                    img_path = candidate
                elif xml_path.parent.name.lower() == "annotations":
                    sibling = xml_path.parent.parent / "images" / filename
                    if sibling.exists():
                        img_path = sibling
            if img_path is None:
                img_path = image_lookup.get(xml_path.stem)
            if img_path is not None and img_path.exists():
                resolved = img_path.resolve()
                if resolved not in seen_images:
                    seen_images.add(resolved)
                    samples.append((img_path, boxes))

    # 2. Load any remaining unlabeled images inside canonical class subfolders
    for subdir in sorted(source_dir.iterdir()):
        if not subdir.is_dir():
            continue
        canonical = canonicalize_label(subdir.name)
        if canonical is None:
            continue
        for img_path in sorted(subdir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            if img_path.resolve() in seen_images:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            xmin, ymin, xmax, ymax = estimate_primary_bbox(img)
            seen_images.add(img_path.resolve())
            samples.append((img_path, [BBoxAnnotation(canonical, xmin, ymin, xmax, ymax)]))
    return samples


def _open_camera_index(index: int) -> Optional[cv2.VideoCapture]:
    """Opens a camera index using DirectShow on Windows for reliable USB webcams."""
    if sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        ok, _ = cap.read()
        if ok:
            return cap
    cap.release()
    return None


def _get_windows_camera_names() -> List[str]:
    """Returns active Windows camera device names via PowerShell PnP query."""
    if not sys.platform.startswith("win"):
        return []
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-PnpDevice -Class Camera,Image -Status OK -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FriendlyName",
            ],
            text=True,
            timeout=8.0,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        return []


def open_usb_webcam(
    camera_arg: str = "AUTO", allow_builtin: bool = False
) -> Tuple[cv2.VideoCapture, int, List[int]]:
    """Opens an external USB webcam (skipping built-in laptop cameras in AUTO mode)."""
    if str(camera_arg).strip().upper() != "AUTO":
        idx = int(str(camera_arg).strip())
        cap = _open_camera_index(idx)
        if cap is None:
            raise RuntimeError(f"Unable to open webcam index {idx}")
        return cap, idx, [idx]

    working: List[int] = []
    for idx in range(5):
        probe = _open_camera_index(idx)
        if probe is not None:
            working.append(idx)
            probe.release()

    if not working:
        raise RuntimeError("No working webcam detected. Plug in your USB webcam and retry.")

    device_names = _get_windows_camera_names()
    builtin_names = [n for n in device_names if any(k in n.lower() for k in BUILTIN_CAMERA_KEYWORDS)]
    external_names = [n for n in device_names if n not in builtin_names]

    if not allow_builtin and device_names and not external_names:
        raise RuntimeError(
            f"External USB webcam not detected (only built-in camera found: {builtin_names}). "
            "Plug in your USB webcam or pass --allow-builtin."
        )

    candidates = list(working)
    if not allow_builtin and builtin_names and 0 in candidates and len(candidates) > 1:
        candidates = [idx for idx in candidates if idx != 0]

    chosen = candidates[0]
    cap = _open_camera_index(chosen)
    if cap is None:
        raise RuntimeError(f"Unable to open USB webcam index {chosen}")
    print(f"Using USB webcam index {chosen} (available indices={candidates}, PnP={device_names})")
    return cap, chosen, candidates


def cmd_capture(args: argparse.Namespace) -> None:
    """Interactive webcam capture tool for building the 6-class dataset."""
    out_dir = Path(args.output)
    for cls_name in TARGET_CLASSES:
        (out_dir / cls_name).mkdir(parents=True, exist_ok=True)

    cap, active_cam, cam_indices = open_usb_webcam(args.camera, allow_builtin=args.allow_builtin)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    active_idx = 0
    show_autobox = True
    n_cls = len(TARGET_CLASSES)
    print(f"Controls: [1-{n_cls}] Select class | [SPACE] Save frame+XML | [B] Toggle auto-box | [C] Switch cam | [Q] Quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            cls_name = TARGET_CLASSES[active_idx]
            compliance, force_n = CLASS_FORCE_MAP[cls_name]
            preview = frame.copy()

            if show_autobox:
                x1, y1, x2, y2 = estimate_primary_bbox(frame)
                cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 220, 0), 2)

            existing_count = len(list((out_dir / cls_name).glob("*.jpg")))
            cv2.putText(
                preview,
                f"Cam #{active_cam} | Class [{active_idx + 1}/{n_cls}]: {cls_name} ({compliance}, {force_n:.1f}N) | Saved: {existing_count}",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                preview,
                f"[1-{n_cls}] Class | [SPACE] Capture | [B] Toggle BBox | [C] Switch Cam | [Q] Quit",
                (16, preview.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                1,
            )
            cv2.imshow("Dataset Helper - Capture", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("1") <= key <= ord("1") + n_cls - 1:
                active_idx = key - ord("1")
            elif key == ord("b"):
                show_autobox = not show_autobox
            elif key == ord("c") and len(cam_indices) > 1:
                next_cam = cam_indices[(cam_indices.index(active_cam) + 1) % len(cam_indices)]
                new_cap = _open_camera_index(next_cam)
                if new_cap is not None:
                    cap.release()
                    cap = new_cap
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    active_cam = next_cam
            elif key == ord(" "):
                idx = len(list((out_dir / cls_name).glob("*.jpg"))) + 1
                stem = f"{cls_name}_{idx:04d}"
                img_path = out_dir / cls_name / f"{stem}.jpg"
                cv2.imwrite(str(img_path), frame)
                if args.write_xml:
                    h, w = frame.shape[:2]
                    x1, y1, x2, y2 = estimate_primary_bbox(frame)
                    write_pascal_voc_xml(
                        out_dir / cls_name / f"{stem}.xml",
                        img_path.name,
                        w,
                        h,
                        [BBoxAnnotation(cls_name, x1, y1, x2, y2)],
                    )
                print(f"Saved {img_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def cmd_verify(args: argparse.Namespace) -> None:
    """Verifies Pascal VOC XML or COCO JSON annotations and writes preview images."""
    dataset_dir = Path(args.dataset)
    preview_dir = Path(args.preview_dir) if args.preview_dir else None
    class_counts: Dict[str, int] = {c: 0 for c in TARGET_CLASSES}
    errors: List[str] = []
    checked = 0

    if args.format == "coco":
        json_files = list(dataset_dir.rglob("*.json"))
        if not json_files:
            raise FileNotFoundError(f"No COCO JSON files found under {dataset_dir}")
        for jf in json_files:
            data = json.loads(jf.read_text(encoding="utf-8"))
            cats = {c["id"]: canonicalize_label(c["name"]) for c in data.get("categories", [])}
            imgs = {im["id"]: im for im in data.get("images", [])}
            for ann in data.get("annotations", []):
                checked += 1
                cls_name = cats.get(ann.get("category_id"))
                im = imgs.get(ann.get("image_id"))
                if cls_name is None or im is None:
                    errors.append(f"{jf.name}: invalid annotation id={ann.get('id')}")
                    continue
                x, y, bw, bh = ann.get("bbox", [0, 0, 0, 0])
                if bw <= 0 or bh <= 0 or x < 0 or y < 0:
                    errors.append(f"{jf.name}: degenerate bbox {ann.get('bbox')}")
                    continue
                class_counts[cls_name] += 1
    else:
        samples = collect_source_samples(dataset_dir)
        for idx, (img_path, boxes) in enumerate(samples):
            img = cv2.imread(str(img_path))
            if img is None:
                errors.append(f"Unreadable image: {img_path}")
                continue
            h, w = img.shape[:2]
            checked += 1
            drawn = img.copy()
            for b in boxes:
                clipped = b.clip(w, h)
                if clipped is None:
                    errors.append(f"Invalid box in {img_path.name}: {b}")
                    continue
                class_counts[clipped.label] += 1
                cv2.rectangle(drawn, (clipped.xmin, clipped.ymin), (clipped.xmax, clipped.ymax), (0, 220, 0), 2)
                cv2.putText(
                    drawn,
                    clipped.label,
                    (clipped.xmin, max(20, clipped.ymin - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 220, 0),
                    2,
                )
            if preview_dir is not None and idx < args.max_previews:
                preview_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(preview_dir / f"preview_{img_path.stem}.jpg"), drawn)

    print(f"Verified {checked} samples in {dataset_dir}")
    for cls_name, cnt in class_counts.items():
        print(f"  {cls_name:12s}: {cnt} boxes")
    if errors:
        print(f"Found {len(errors)} issues (showing up to 10):")
        for err in errors[:10]:
            print(f"  - {err}")
    else:
        print("Annotation verification passed with 0 errors.")


def cmd_prepare(args: argparse.Namespace) -> None:
    """Splits samples 80/10/10 (train/val/test) and applies RRL augmentations to train."""
    source_dir = Path(args.source)
    output_dir = Path(args.output)
    rng = random.Random(args.seed)

    if output_dir.exists() and args.clean:
        def _handle_readonly(func, path, _exc_info):
            os.chmod(path, stat.S_IWRITE)
            func(path)
        shutil.rmtree(output_dir, onerror=_handle_readonly)

    samples = collect_source_samples(source_dir)
    if not samples:
        raise RuntimeError(f"No valid labeled or class-grouped images found in {source_dir}")

    # Group by primary class so 80/10/10 split is stratified across all 6 classes
    grouped: Dict[str, List[Tuple[Path, List[BBoxAnnotation]]]] = {c: [] for c in TARGET_CLASSES}
    for img_path, boxes in samples:
        grouped[boxes[0].label].append((img_path, boxes))

    splits: Dict[str, List[Tuple[Path, List[BBoxAnnotation]]]] = {"train": [], "val": [], "test": []}
    for cls_name, items in grouped.items():
        if not items:
            print(f"[WARN] No samples found for class '{cls_name}'")
            continue
        rng.shuffle(items)
        n = len(items)
        train_ratio, val_ratio, _ = TRAIN_VAL_TEST_SPLIT
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1 if n >= 3 else 0, int(round(n * val_ratio)))
        if n_train + n_val >= n and n >= 3:
            n_train = max(1, n - 2)
            n_val = 1
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])

    counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for split_name, split_items in splits.items():
        img_out_dir = output_dir / split_name / "images"
        ann_out_dir = output_dir / split_name / "Annotations"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        ann_out_dir.mkdir(parents=True, exist_ok=True)

        for idx, (img_path, boxes) in enumerate(split_items):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            clipped = [b for b in (box.clip(w, h) for box in boxes) if b is not None]
            if not clipped:
                continue

            stem = f"{clipped[0].label}_{split_name}_{idx:04d}"
            cv2.imwrite(str(img_out_dir / f"{stem}.jpg"), img)
            write_pascal_voc_xml(ann_out_dir / f"{stem}.xml", f"{stem}.jpg", w, h, clipped)
            counts[split_name] += 1

            if split_name == "train":
                for aug_i in range(1, args.aug_per_image + 1):
                    aug_img, aug_boxes = augment_sample(img, clipped, aug_i, rng)
                    if not aug_boxes:
                        continue
                    ah, aw = aug_img.shape[:2]
                    aug_stem = f"{stem}_aug{aug_i}"
                    cv2.imwrite(str(img_out_dir / f"{aug_stem}.jpg"), aug_img)
                    write_pascal_voc_xml(
                        ann_out_dir / f"{aug_stem}.xml", f"{aug_stem}.jpg", aw, ah, aug_boxes
                    )
                    counts[split_name] += 1

    print(f"Prepared Pascal VOC dataset at {output_dir}:")
    print(f"  train: {counts['train']} images (augmented x{args.aug_per_image + 1})")
    print(f"  val  : {counts['val']} images (unaugmented)")
    print(f"  test : {counts['test']} images (unaugmented)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dataset capture, verification, and RRL augmentation helper.")
    sub = parser.add_subparsers(dest="command", required=True)

    cap_p = sub.add_parser("capture", help="Capture webcam images per class.")
    cap_p.add_argument("--camera", default="AUTO", help="Webcam index or AUTO (prefers external USB webcam).")
    cap_p.add_argument("--allow-builtin", action="store_true", help="Allow built-in laptop camera if no USB webcam.")
    cap_p.add_argument("--output", type=Path, default=BASE_DIR / "dataset", help="Output root directory.")
    cap_p.add_argument("--write-xml", action="store_true", help="Also save auto-estimated Pascal VOC XML.")

    ver_p = sub.add_parser("verify", help="Verify annotations and optionally save box previews.")
    ver_p.add_argument("--dataset", type=Path, default=BASE_DIR / "dataset_prepared", help="Dataset directory.")
    ver_p.add_argument("--format", choices=("voc", "coco"), default="voc")
    ver_p.add_argument("--preview-dir", type=Path, default=BASE_DIR / "label_previews")
    ver_p.add_argument("--max-previews", type=int, default=24)

    prep_p = sub.add_parser("prepare", help="Create 80/10/10 Pascal VOC splits with RRL augmentations.")
    prep_p.add_argument("--source", type=Path, default=BASE_DIR / "dataset", help="Raw or XML dataset dir.")
    prep_p.add_argument("--output", type=Path, default=BASE_DIR / "dataset_prepared", help="Prepared VOC dir.")
    prep_p.add_argument("--aug-per-image", type=int, default=5, help="Augmented variants per train image.")
    prep_p.add_argument("--seed", type=int, default=42)
    prep_p.add_argument("--clean", action="store_true", help="Remove existing output dir before preparing.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "capture":
        cmd_capture(args)
    elif args.command == "verify":
        cmd_verify(args)
    elif args.command == "prepare":
        cmd_prepare(args)


if __name__ == "__main__":
    main()
