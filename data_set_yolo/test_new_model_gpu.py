from pathlib import Path
from tkinter import Tk, filedialog
import sys

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent

# Укажи путь к новой модели после обучения
MODEL_PATH = ROOT / "runs" / "forest_seg_new_gpu" / "weights" / "best.pt"

# Куда сохранять результаты
OUTPUT_DIR = ROOT / "manual_test_results_gpu"

# Параметры проверки
IMGSZ = 640
CONF = 0.35


def choose_image():
    root = Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Выбери фото для проверки модели",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
            ("All files", "*.*"),
        ],
    )
    return Path(file_path) if file_path else None


def get_class_name(names, cls_id: int) -> str:
    if isinstance(names, dict):
        return names.get(cls_id, str(cls_id))
    if isinstance(names, list) and 0 <= cls_id < len(names):
        return names[cls_id]
    return str(cls_id)


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл модели:\n{MODEL_PATH}\n\n"
            f"Проверь MODEL_PATH в коде."
        )

    image_path = choose_image()
    if image_path is None:
        print("Файл не выбран.")
        return

    model = YOLO(str(MODEL_PATH))

    results = model.predict(
        source=str(image_path),
        imgsz=IMGSZ,
        conf=CONF,
        retina_masks=True,
        save=True,
        project=str(OUTPUT_DIR),
        name=image_path.stem,
        exist_ok=True,
    )

    if not results:
        print("Модель не вернула результатов.")
        return

    r = results[0]
    boxes = r.boxes
    masks = r.masks

    save_folder = OUTPUT_DIR / image_path.stem
    print(f"\nРезультат сохранён в:\n{save_folder}")

    if boxes is None or len(boxes) == 0:
        print("Вырубка не обнаружена.")
        return

    print(f"Найдено зон вырубки: {len(boxes)}")

    for i, box in enumerate(boxes, start=1):
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = get_class_name(model.names, cls_id)

        x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]

        print(
            f"{i}. class={class_name}, confidence={conf:.3f}, "
            f"box=({x1}, {y1}, {x2}, {y2})"
        )

    if masks is not None and masks.data is not None:
        print(f"Масок сегментации: {len(masks.data)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\nОШИБКА:")
        print(e)
        sys.exit(1)