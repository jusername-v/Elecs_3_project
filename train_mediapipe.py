"""Custom MediaPipe Object Detector training and vision evaluation pipeline.

Trains an object detector (MobileNetV2 / MobileNet-MultiAvg backbone) on the
6 robotic gripping classes for 100 epochs (Cong & Phuong, 2025), exports a
quantized `.tflite` model with metadata (`grip_force_detector.tflite`), and
logs Vision Stage metrics aligned with Li (2026) and Wei et al. (2024):
  - Precision, Recall, F1-score
  - mAP@0.50 (mAP50) and mAP@0.50:0.95
  - Object Identification Accuracy (%)
  - Mean/P95 Inference Time (ms) and FPS
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import (
    BASE_DIR,
    DEFAULT_EPOCHS,
    DEFAULT_MODEL_PATH,
    IMAGE_EXTS,
    TARGET_CLASSES,
    TRAIN_VAL_TEST_SPLIT,
    canonicalize_label,
)
from dataset_helper import (
    BBoxAnnotation,
    augment_sample,
    collect_source_samples,
    read_pascal_voc_xml,
    write_pascal_voc_xml,
)


def ensure_voc_structure(split_dir: Path, staging_dir: Path) -> Path:
    """Normalizes flat XML+JPG or Pascal VOC directories into images/+Annotations/."""
    images_dir = split_dir / "images"
    ann_dir = split_dir / "Annotations"
    if images_dir.is_dir() and ann_dir.is_dir():
        return split_dir

    samples = collect_source_samples(split_dir)
    if not samples:
        raise RuntimeError(f"No valid images/annotations found in {split_dir}")

    out_images = staging_dir / "images"
    out_anns = staging_dir / "Annotations"
    out_images.mkdir(parents=True, exist_ok=True)
    out_anns.mkdir(parents=True, exist_ok=True)

    for idx, (img_path, boxes) in enumerate(samples):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        clipped = [b for b in (box.clip(w, h) for box in boxes) if b is not None]
        if not clipped:
            continue
        filename = f"{img_path.stem}_{idx:04d}.jpg"
        cv2.imwrite(str(out_images / filename), img)
        write_pascal_voc_xml(out_anns / f"{Path(filename).stem}.xml", filename, w, h, clipped)

    return staging_dir


def load_voc_ground_truth(voc_dir: Path) -> List[Tuple[Path, List[BBoxAnnotation]]]:
    """Loads ground-truth bounding boxes from a Pascal VOC directory."""
    ann_dir = voc_dir / "Annotations"
    img_dir = voc_dir / "images"
    records: List[Tuple[Path, List[BBoxAnnotation]]] = []

    if ann_dir.is_dir() and img_dir.is_dir():
        img_map = {p.name: p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        stem_map = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        for xml_path in sorted(ann_dir.glob("*.xml")):
            filename, boxes = read_pascal_voc_xml(xml_path)
            if not boxes:
                continue
            img_path = img_map.get(filename or "") or stem_map.get(xml_path.stem)
            if img_path is not None:
                records.append((img_path, boxes))
        return records

    return collect_source_samples(voc_dir)


def compute_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """Computes Intersection over Union for two [xmin, ymin, xmax, ymax] boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Computes COCO 101-point interpolated Average Precision."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    recall_points = np.linspace(0.0, 1.0, 101)
    interp = np.interp(recall_points, mrec, mpre)
    return float(np.mean(interp))


def evaluate_tflite_vision_metrics(
    tflite_path: Path,
    test_records: Sequence[Tuple[Path, List[BBoxAnnotation]]],
    score_threshold: float = 0.25,
) -> Dict[str, object]:
    """Benchmarks the exported .tflite model using MediaPipe ObjectDetector."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    base_options = mp_python.BaseOptions(model_asset_path=str(tflite_path))
    options = mp_vision.ObjectDetectorOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        score_threshold=score_threshold,
        max_results=10,
    )

    latencies_ms: List[float] = []
    # pred_by_class[cls] = list of (img_idx, score, box_tuple)
    preds_by_class: Dict[str, List[Tuple[int, float, Tuple[float, float, float, float]]]] = {
        c: [] for c in TARGET_CLASSES
    }
    gt_by_class_img: Dict[str, Dict[int, List[Tuple[float, float, float, float]]]] = {
        c: {} for c in TARGET_CLASSES
    }

    total_gt_objects = 0
    correctly_identified = 0
    cm_labels = list(TARGET_CLASSES) + ["missed_gt"]
    confusion_matrix: Dict[str, Dict[str, int]] = {
        gt_cls: {pred_cls: 0 for pred_cls in cm_labels} for gt_cls in TARGET_CLASSES
    }

    with mp_vision.ObjectDetector.create_from_options(options) as detector:
        for img_idx, (img_path, gt_boxes) in enumerate(test_records):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            t0 = time.perf_counter()
            result = detector.detect(mp_image)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if img_idx > 0:  # Skip first warmup frame for steady-state FPS
                latencies_ms.append(dt_ms)

            img_preds: List[Tuple[str, float, Tuple[float, float, float, float]]] = []
            for det in result.detections:
                if not det.categories:
                    continue
                cat = det.categories[0]
                cls_name = canonicalize_label(cat.category_name or "")
                if cls_name not in preds_by_class:
                    continue
                bb = det.bounding_box
                box = (float(bb.origin_x), float(bb.origin_y), float(bb.origin_x + bb.width), float(bb.origin_y + bb.height))
                score = float(cat.score)
                preds_by_class[cls_name].append((img_idx, score, box))
                img_preds.append((cls_name, score, box))

            for gt in gt_boxes:
                gt_box = (float(gt.xmin), float(gt.ymin), float(gt.xmax), float(gt.ymax))
                gt_by_class_img[gt.label].setdefault(img_idx, []).append(gt_box)
                total_gt_objects += 1

                # Object Identification Accuracy & Confusion Matrix: best-overlapping prediction
                best_iou = 0.0
                best_pred_cls: Optional[str] = None
                for p_cls, _p_score, p_box in img_preds:
                    iou = compute_iou(gt_box, p_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_pred_cls = p_cls
                if best_iou >= 0.50 and best_pred_cls is not None:
                    confusion_matrix[gt.label][best_pred_cls] += 1
                    if best_pred_cls == gt.label:
                        correctly_identified += 1
                else:
                    confusion_matrix[gt.label]["missed_gt"] += 1

    iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    per_class: Dict[str, Dict[str, float]] = {}

    for cls_name in TARGET_CLASSES:
        cls_preds = sorted(preds_by_class[cls_name], key=lambda item: item[1], reverse=True)
        cls_gt_map = gt_by_class_img[cls_name]
        n_gt = sum(len(v) for v in cls_gt_map.values())

        aps: List[float] = []
        p50 = 0.0
        r50 = 0.0

        for thr in iou_thresholds:
            matched: Dict[int, List[bool]] = {k: [False] * len(v) for k, v in cls_gt_map.items()}
            tp = np.zeros(len(cls_preds), dtype=np.float32)
            fp = np.zeros(len(cls_preds), dtype=np.float32)

            for i, (img_idx, _score, p_box) in enumerate(cls_preds):
                gt_list = cls_gt_map.get(img_idx, [])
                best_iou = 0.0
                best_j = -1
                for j, g_box in enumerate(gt_list):
                    if matched[img_idx][j]:
                        continue
                    iou = compute_iou(p_box, g_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_iou >= thr and best_j >= 0:
                    matched[img_idx][best_j] = True
                    tp[i] = 1.0
                else:
                    fp[i] = 1.0

            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            recalls = cum_tp / max(n_gt, 1)
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
            ap = compute_ap_101(recalls, precisions) if n_gt > 0 else 0.0
            aps.append(ap)
            if thr == 0.50:
                p50 = float(cum_tp[-1] / max(len(cls_preds), 1)) if cls_preds else 0.0
                r50 = float(cum_tp[-1] / max(n_gt, 1)) if n_gt > 0 else 0.0

        f1_50 = (2.0 * p50 * r50 / (p50 + r50)) if (p50 + r50) > 0.0 else 0.0
        per_class[cls_name] = {
            "gt_count": float(n_gt),
            "precision_50": p50,
            "recall_50": r50,
            "f1_50": f1_50,
            "ap50": aps[0],
            "ap50_95": float(np.mean(aps)),
        }

    active = [v for v in per_class.values() if v["gt_count"] > 0]
    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    fps = 1000.0 / mean_lat if mean_lat > 0.0 else 0.0

    return {
        "precision": float(np.mean([v["precision_50"] for v in active])) if active else 0.0,
        "recall": float(np.mean([v["recall_50"] for v in active])) if active else 0.0,
        "f1_score": float(np.mean([v["f1_50"] for v in active])) if active else 0.0,
        "mAP50": float(np.mean([v["ap50"] for v in active])) if active else 0.0,
        "mAP50_95": float(np.mean([v["ap50_95"] for v in active])) if active else 0.0,
        "object_id_accuracy_pct": (correctly_identified / max(total_gt_objects, 1)) * 100.0,
        "inference_time_ms": mean_lat,
        "inference_time_p95_ms": p95_lat,
        "fps": fps,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix,
    }


def load_mediapipe_datasets(args: argparse.Namespace, temp_root: Path):
    """Loads train, validation, and test datasets via mediapipe_model_maker."""
    from mediapipe_model_maker import object_detector

    dataset_path = Path(args.dataset)
    if args.format == "coco":
        if (dataset_path / "train").is_dir() and (dataset_path / "val").is_dir():
            train_data = object_detector.Dataset.from_coco_folder(str(dataset_path / "train"))
            val_data = object_detector.Dataset.from_coco_folder(str(dataset_path / "val"))
            test_dir = dataset_path / "test"
            test_data = (
                object_detector.Dataset.from_coco_folder(str(test_dir))
                if test_dir.is_dir()
                else val_data
            )
            return train_data, val_data, test_data, []
        full_data = object_detector.Dataset.from_coco_folder(str(dataset_path))
        train_data, rest_data = full_data.split(0.80)
        val_data, test_data = rest_data.split(0.50)
        return train_data, val_data, test_data, []

    # Pascal VOC mode: check pre-split train/val/test (or train/valid)
    train_sub = dataset_path / "train"
    val_sub = dataset_path / "val" if (dataset_path / "val").is_dir() else dataset_path / "valid"
    test_sub = dataset_path / "test"

    if train_sub.is_dir() and val_sub.is_dir():
        train_voc = ensure_voc_structure(train_sub, temp_root / "train")
        val_voc = ensure_voc_structure(val_sub, temp_root / "val")
        if test_sub.is_dir():
            test_voc = ensure_voc_structure(test_sub, temp_root / "test")
            test_data = object_detector.Dataset.from_pascal_voc_folder(str(test_voc))
        else:
            val_full = object_detector.Dataset.from_pascal_voc_folder(str(val_voc))
            val_data, test_data = val_full.split(0.50)
            return (
                object_detector.Dataset.from_pascal_voc_folder(str(train_voc)),
                val_data,
                test_data,
                load_voc_ground_truth(val_voc),
            )
        return (
            object_detector.Dataset.from_pascal_voc_folder(str(train_voc)),
            object_detector.Dataset.from_pascal_voc_folder(str(val_voc)),
            test_data,
            load_voc_ground_truth(test_voc),
        )

    # Single unsplit Pascal VOC folder -> 80/10/10 split + RRL training augmentations
    samples = collect_source_samples(dataset_path)
    if not samples:
        raise RuntimeError(f"No valid VOC/image samples found in {dataset_path}")

    rng = random.Random(args.seed)
    rng.shuffle(samples)
    n = len(samples)
    n_train = max(1, int(round(n * 0.80)))
    n_val = max(1 if n >= 3 else 0, int(round(n * 0.10)))
    split_map = {
        "train": samples[:n_train],
        "val": samples[n_train : n_train + n_val],
        "test": samples[n_train + n_val :] or samples[n_train : n_train + n_val],
    }

    voc_dirs: Dict[str, Path] = {}
    for split_name, items in split_map.items():
        s_dir = temp_root / split_name
        (s_dir / "images").mkdir(parents=True, exist_ok=True)
        (s_dir / "Annotations").mkdir(parents=True, exist_ok=True)
        for idx, (img_path, boxes) in enumerate(items):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            stem = f"{boxes[0].label}_{split_name}_{idx:04d}"
            cv2.imwrite(str(s_dir / "images" / f"{stem}.jpg"), img)
            write_pascal_voc_xml(s_dir / "Annotations" / f"{stem}.xml", f"{stem}.jpg", w, h, boxes)
            if split_name == "train" and args.aug_per_image > 0:
                for aug_i in range(1, args.aug_per_image + 1):
                    aug_img, aug_boxes = augment_sample(img, boxes, aug_i, rng)
                    if aug_boxes:
                        ah, aw = aug_img.shape[:2]
                        aug_stem = f"{stem}_aug{aug_i}"
                        cv2.imwrite(str(s_dir / "images" / f"{aug_stem}.jpg"), aug_img)
                        write_pascal_voc_xml(
                            s_dir / "Annotations" / f"{aug_stem}.xml", f"{aug_stem}.jpg", aw, ah, aug_boxes
                        )
        voc_dirs[split_name] = s_dir

    return (
        object_detector.Dataset.from_pascal_voc_folder(str(voc_dirs["train"])),
        object_detector.Dataset.from_pascal_voc_folder(str(voc_dirs["val"])),
        object_detector.Dataset.from_pascal_voc_folder(str(voc_dirs["test"])),
        load_voc_ground_truth(voc_dirs["test"]),
    )


def resolve_supported_model(object_detector_mod, model_key: str):
    """Maps CLI backbone name to MediaPipe Model Maker SupportedModels enum."""
    mapping = {
        "mobilenet_v2": object_detector_mod.SupportedModels.MOBILENET_V2,
        "mobilenet_v2_i320": object_detector_mod.SupportedModels.MOBILENET_V2_I320,
        "mobilenet_multi_avg": object_detector_mod.SupportedModels.MOBILENET_MULTI_AVG,
        "mobilenet_multi_avg_i384": object_detector_mod.SupportedModels.MOBILENET_MULTI_AVG_I384,
    }
    return mapping[model_key]


def save_vision_reports(
    export_dir: Path,
    coco_metrics: Dict[str, object],
    tflite_metrics: Optional[Dict[str, object]],
) -> None:
    """Writes training_metrics.json and vision_evaluation_report.csv."""
    export_dir.mkdir(parents=True, exist_ok=True)
    payload = {"coco_eval_metrics": coco_metrics, "tflite_test_metrics": tflite_metrics or {}}
    (export_dir / "training_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if tflite_metrics and "per_class" in tflite_metrics:
        csv_path = export_dir / "vision_evaluation_report.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["class", "gt_count", "precision_50", "recall_50", "f1_50", "mAP50", "mAP50_95"])
            for cls_name, stats in tflite_metrics["per_class"].items():
                writer.writerow(
                    [
                        cls_name,
                        int(stats["gt_count"]),
                        f"{stats['precision_50']:.4f}",
                        f"{stats['recall_50']:.4f}",
                        f"{stats['f1_50']:.4f}",
                        f"{stats['ap50']:.4f}",
                        f"{stats['ap50_95']:.4f}",
                    ]
                )
            writer.writerow(
                [
                    "OVERALL",
                    "-",
                    f"{tflite_metrics['precision']:.4f}",
                    f"{tflite_metrics['recall']:.4f}",
                    f"{tflite_metrics['f1_score']:.4f}",
                    f"{tflite_metrics['mAP50']:.4f}",
                    f"{tflite_metrics['mAP50_95']:.4f}",
                ]
            )

    if tflite_metrics and "confusion_matrix" in tflite_metrics:
        cm_path = export_dir / "confusion_matrix.csv"
        cm: Dict[str, Dict[str, int]] = tflite_metrics["confusion_matrix"]
        cols = list(TARGET_CLASSES) + ["missed_gt"]
        with cm_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["gt_class / pred_class"] + cols)
            for gt_cls in TARGET_CLASSES:
                writer.writerow([gt_cls] + [cm[gt_cls][c] for c in cols])


def print_vision_summary(tflite_metrics: Dict[str, object]) -> None:
    """Prints Vision Stage metrics and confusion matrix."""
    print("\n=== TFLite Vision Evaluation Summary (Test Set) ===")
    print(f"  Precision            : {tflite_metrics['precision']:.4f}")
    print(f"  Recall               : {tflite_metrics['recall']:.4f}")
    print(f"  F1-Score             : {tflite_metrics['f1_score']:.4f}")
    print(f"  mAP@0.50 (mAP50)     : {tflite_metrics['mAP50']:.4f}")
    print(f"  mAP@0.50:0.95        : {tflite_metrics['mAP50_95']:.4f}")
    print(f"  Object ID Accuracy   : {tflite_metrics['object_id_accuracy_pct']:.2f}%")
    print(f"  Mean Inference Time  : {tflite_metrics['inference_time_ms']:.2f} ms")
    print(f"  Throughput           : {tflite_metrics['fps']:.2f} FPS")
    cm: Dict[str, Dict[str, int]] = tflite_metrics.get("confusion_matrix", {})
    if cm:
        cols = list(TARGET_CLASSES) + ["missed_gt"]
        print("\n=== Confusion Matrix (rows=GT, cols=Pred @ IoU>=0.50) ===")
        header_lbl = "GT / Pred"
        print(f"{header_lbl:12s} " + " ".join(f"{c[:9]:>10s}" for c in cols))
        for gt_cls in TARGET_CLASSES:
            print(f"{gt_cls:12s} " + " ".join(f"{cm[gt_cls][c]:10d}" for c in cols))


def train_and_evaluate(args: argparse.Namespace) -> None:
    """Executes end-to-end 100-epoch MediaPipe training, export, and evaluation."""
    try:
        from mediapipe_model_maker import object_detector, quantization
    except ImportError as exc:
        raise SystemExit(
            "mediapipe-model-maker is required for training (Python 3.11 + TensorFlow 2.15). "
            f"Import error: {exc}"
        ) from exc

    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    output_tflite = Path(args.output_model)

    with tempfile.TemporaryDirectory(prefix="mp_voc_") as tmp:
        train_data, val_data, test_data, test_records = load_mediapipe_datasets(args, Path(tmp))

        hparams = object_detector.HParams(
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            epochs=args.epochs,
            export_dir=str(export_dir),
        )
        options = object_detector.ObjectDetectorOptions(
            supported_model=resolve_supported_model(object_detector, args.model),
            hparams=hparams,
        )

        print(f"Starting MediaPipe ObjectDetector training: model={args.model}, epochs={args.epochs}")
        model = object_detector.ObjectDetector.create(
            train_data=train_data,
            validation_data=val_data,
            options=options,
        )

        eval_loss, coco_metrics = model.evaluate(test_data, batch_size=args.batch_size)
        print(f"Model Maker Test Loss: {eval_loss}")
        print(f"Model Maker COCO Metrics: {coco_metrics}")

        quant_cfg = None
        if args.quantize == "int8":
            quant_cfg = quantization.QuantizationConfig.for_int8(representative_data=val_data)
        elif args.quantize == "fp16":
            quant_cfg = quantization.QuantizationConfig.for_float16()

        exported_name = output_tflite.name
        if quant_cfg is not None:
            model.export_model(model_name=exported_name, quantization_config=quant_cfg)
        else:
            model.export_model(model_name=exported_name)

        exported_file = export_dir / exported_name
        if exported_file.resolve() != output_tflite.resolve():
            shutil.copy2(exported_file, output_tflite)

        tflite_metrics: Optional[Dict[str, object]] = None
        if test_records:
            tflite_metrics = evaluate_tflite_vision_metrics(output_tflite, test_records)
            print_vision_summary(tflite_metrics)

        serializable_coco = {
            k: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v)
            for k, v in dict(coco_metrics).items()
        }
        save_vision_reports(export_dir, serializable_coco, tflite_metrics)
        print(f"\nExported quantized model to: {output_tflite}")


def run_eval_only(args: argparse.Namespace) -> None:
    """Evaluates an existing .tflite model via MediaPipe Tasks without retraining."""
    model_path = Path(args.eval_only)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    dataset_path = Path(args.dataset)
    test_dir = dataset_path / "test"
    if not test_dir.is_dir():
        test_dir = dataset_path / "val" if (dataset_path / "val").is_dir() else dataset_path / "valid"
    if not test_dir.is_dir():
        test_dir = dataset_path
    records = load_voc_ground_truth(test_dir)
    if not records:
        raise RuntimeError(f"No evaluation records found in {test_dir}")
    metrics = evaluate_tflite_vision_metrics(model_path, records, score_threshold=args.eval_score_threshold)
    print_vision_summary(metrics)
    save_vision_reports(Path(args.export_dir), {}, metrics)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train custom MediaPipe ObjectDetector (100 epochs).")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=BASE_DIR / "dataset_prepared",
        help="Dataset root (Pascal VOC train/val/test or unsplit VOC/COCO folder).",
    )
    parser.add_argument("--format", choices=("voc", "coco"), default="voc")
    parser.add_argument(
        "--model",
        choices=("mobilenet_v2", "mobilenet_v2_i320", "mobilenet_multi_avg", "mobilenet_multi_avg_i384"),
        default="mobilenet_v2",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Training epochs (default: 100).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.3)
    parser.add_argument("--quantize", choices=("int8", "fp16", "none"), default="int8")
    parser.add_argument("--aug-per-image", type=int, default=4, help="Augmentations if dataset is unsplit.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-dir", type=Path, default=BASE_DIR / "models")
    parser.add_argument("--output-model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--eval-only", type=Path, default=None, help="Verify/benchmark an existing .tflite model.")
    parser.add_argument("--eval-score-threshold", type=float, default=0.25)
    return parser


if __name__ == "__main__":
    parsed = build_parser().parse_args()
    if parsed.eval_only is not None:
        run_eval_only(parsed)
    else:
        train_and_evaluate(parsed)
