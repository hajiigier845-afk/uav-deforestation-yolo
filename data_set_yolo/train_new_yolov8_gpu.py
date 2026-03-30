from pathlib import Path
import sys
import os

from ultralytics import YOLO

try:
    import torch
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "data.yaml"
RUNS_DIR = ROOT / "runs"
RUN_NAME = "forest_seg_new_gpu"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Новое обучение: не от старой custom-модели, а от официальной pretrained YOLOv8 seg
MODEL_WEIGHTS = "yolov8s-seg.pt"

# Настройки
EPOCHS = 60
IMGSZ = 640
PATIENCE = 15
SEED = 42
SAVE_PERIOD = 5

# GPU
DEVICE = 0              # первый GPU
BATCH = -1              # auto batch под память GPU
WORKERS = min(8, max(2, (os.cpu_count() or 4) // 2))

# Фиксируем optimizer вручную, чтобы он не переписал lr как раньше
OPTIMIZER = "AdamW"
LR0 = 0.0008
LRF = 0.01
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 3.0

# Умеренные аугментации
HSV_H = 0.015
HSV_S = 0.35
HSV_V = 0.20
DEGREES = 8.0
TRANSLATE = 0.04
SCALE = 0.10
FLIPLR = 0.5
FLIPUD = 0.5
MOSAIC = 1.0
CLOSE_MOSAIC = 10


def ensure_exists(path: Path, label: str):
    if not path.exists():
        raise FileNotFoundError(f"Не найден {label}: {path}")


def collect_images(folder: Path):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def validate_dataset():
    ensure_exists(DATA_YAML, "data.yaml")

    required_dirs = [
        ROOT / "images" / "train",
        ROOT / "images" / "val",
        ROOT / "labels" / "train",
        ROOT / "labels" / "val",
    ]
    for p in required_dirs:
        ensure_exists(p, "папка датасета")

    issues = []

    for split in ("train", "val"):
        img_dir = ROOT / "images" / split
        lbl_dir = ROOT / "labels" / split

        images = collect_images(img_dir)
        if not images:
            issues.append(f"[{split}] нет изображений в {img_dir}")
            continue

        missing_labels = []
        for img in images:
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.exists():
                missing_labels.append(img.name)

        if missing_labels:
            preview = "\n".join(f"  - {name}" for name in missing_labels[:20])
            issues.append(
                f"[{split}] у {len(missing_labels)} изображений нет пары .txt:\n{preview}"
            )

    if issues:
        raise RuntimeError("Проблемы в датасете:\n\n" + "\n\n".join(issues))


def validate_gpu():
    if torch is None:
        raise RuntimeError(
            "PyTorch не импортируется. Установи версию PyTorch с поддержкой CUDA."
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU/CUDA не доступна.\n"
            "Этот скрипт специально запускает обучение только на GPU."
        )

    print(f"GPU: {torch.cuda.get_device_name(0)}")


def main():
    validate_dataset()
    validate_gpu()

    print("=" * 60)
    print("NEW YOLOv8 Segmentation training on GPU")
    print("=" * 60)
    print(f"Dataset YAML : {DATA_YAML}")
    print(f"Model        : {MODEL_WEIGHTS}")
    print(f"Device       : cuda:{DEVICE}")
    print(f"Epochs       : {EPOCHS}")
    print(f"Image size   : {IMGSZ}")
    print(f"Batch        : {BATCH} (auto)")
    print(f"Workers      : {WORKERS}")
    print(f"Optimizer    : {OPTIMIZER}")
    print(f"LR0          : {LR0}")
    print("=" * 60)

    model = YOLO(MODEL_WEIGHTS)

    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        seed=SEED,
        deterministic=True,
        patience=PATIENCE,
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=True,

        pretrained=True,
        optimizer=OPTIMIZER,
        lr0=LR0,
        lrf=LRF,
        weight_decay=WEIGHT_DECAY,
        warmup_epochs=WARMUP_EPOCHS,
        cos_lr=True,

        amp=True,
        cache="disk",
        save=True,
        save_period=SAVE_PERIOD,
        val=True,
        plots=True,
        verbose=True,

        overlap_mask=True,
        mask_ratio=4,

        hsv_h=HSV_H,
        hsv_s=HSV_S,
        hsv_v=HSV_V,
        degrees=DEGREES,
        translate=TRANSLATE,
        scale=SCALE,
        fliplr=FLIPLR,
        flipud=FLIPUD,
        mosaic=MOSAIC,
        close_mosaic=CLOSE_MOSAIC,
        mixup=0.0,
        copy_paste=0.0,
    )

    best_model = RUNS_DIR / RUN_NAME / "weights" / "best.pt"
    ensure_exists(best_model, "best.pt после обучения")

    print("\nФинальная валидация best.pt ...")
    best = YOLO(str(best_model))
    metrics = best.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=IMGSZ,
        batch=1,
        device=DEVICE,
        workers=WORKERS,
        plots=True,
    )

    print("\nГотово.")
    print(f"Лучшая модель: {best_model}")

    try:
        if hasattr(metrics, "seg") and metrics.seg is not None:
            print(f"seg mAP50-95: {metrics.seg.map:.4f}")
            print(f"seg mAP50   : {metrics.seg.map50:.4f}")
        if hasattr(metrics, "box") and metrics.box is not None:
            print(f"box mAP50-95: {metrics.box.map:.4f}")
            print(f"box mAP50   : {metrics.box.map50:.4f}")
    except Exception:
        print("Метрики сохранены в runs, но текстом вывести их не удалось.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\nОШИБКА:")
        print(e)
        sys.exit(1)