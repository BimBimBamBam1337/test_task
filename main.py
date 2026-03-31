import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Детекция состояния столика по видео")
    parser.add_argument("--video", required=True, help="Путь к входному видео")
    parser.add_argument("--output", default="output.mp4", help="Путь к выходному видео")
    parser.add_argument(
        "--select-roi", action="store_true", help="Выбрать ROI столика заново"
    )
    parser.add_argument("--roi-file", default="roi.json", help="Файл с сохранённым ROI")
    parser.add_argument(
        "--skip-frames",
        type=int,
        default=5,
        help="Обрабатывать каждый N-й кадр (по умолчанию 5)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.4,
        help="Порог уверенности YOLO (по умолчанию 0.4)",
    )
    parser.add_argument(
        "--debounce",
        type=int,
        default=17,
        help="Кол-во кадров гистерезиса для смены состояния (по умолчанию 10)",
    )
    parser.add_argument(
        "--overlap-threshold",
        type=float,
        default=0.5,
        help="Минимальное пересечение bbox с ROI (по умолчанию 0.3)",
    )
    return parser.parse_args()


def load_roi(roi_file):
    """Загрузить ROI из JSON-файла"""
    path = Path(roi_file)
    if path.exists():
        with open(path) as f:
            data = json.load(f)
            return (data["x"], data["y"], data["w"], data["h"])
    return None


def save_roi(roi_file, x, y, w, h):
    """Сохранить ROI в JSON-файл"""
    with open(roi_file, "w") as f:
        json.dump({"x": x, "y": y, "w": w, "h": h}, f, indent=2)


def select_roi_interactive(frame):
    """Интерактивный выбор ROI столика"""
    print("Выберите область столика мышкой и нажмите ENTER или SPACE")
    print("Нажмите 'c' для отмены выбора")
    roi = cv2.selectROI("Выберите столик", frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Выберите столик")
    x, y, w, h = roi
    if w == 0 or h == 0:
        print("ROI не выбран, выход")
        sys.exit(1)
    return (x, y, w, h)


def compute_overlap_ratio(person_bbox, table_roi):
    """
    Вычисляет отношение площади пересечения к площади bbox человека
    person_bbox: (x1, y1, x2, y2)
    table_roi: (x, y, w, h)
    """
    px1, py1, px2, py2 = person_bbox
    tx, ty, tw, th = table_roi
    tx1, ty1, tx2, ty2 = tx, ty, tx + tw, ty + th

    inter_x1 = max(px1, tx1)
    inter_y1 = max(py1, ty1)
    inter_x2 = min(px2, tx2)
    inter_y2 = min(py2, ty2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    person_area = (px2 - px1) * (py2 - py1)
    if person_area == 0:
        return 0.0

    return inter_area / person_area


def is_person_at_table(person_boxes, table_roi, threshold):
    """Проверяет, есть ли хотя бы один человек у столика."""
    for bbox in person_boxes:
        if compute_overlap_ratio(bbox, table_roi) >= threshold:
            return True
    return False


def format_time(seconds):
    """Форматирует секунды в MM:SS.ms"""
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:05.2f}"


def draw_visualization(frame, table_roi, state, current_time, person_boxes=None):
    """Рисует визуализацию на кадре"""
    frame = frame.copy()
    x, y, w, h = table_roi

    color = (0, 255, 0) if state == "empty" else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)

    label = "EMPTY" if state == "empty" else "OCCUPIED"
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(frame, (x, y - 30), (x + label_size[0] + 10, y), color, -1)
    cv2.putText(
        frame, label, (x + 5, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
    )

    time_str = format_time(current_time)
    cv2.putText(
        frame, time_str, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
    )

    if person_boxes:
        for px1, py1, px2, py2 in person_boxes:
            cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 200, 0), 1)

    return frame


def calculate_statistics(events_df):
    """Вычисляет статистику по событиям"""
    gaps = []

    left_events = events_df[events_df["event"] == "person_left"].reset_index(drop=True)
    arrived_events = events_df[events_df["event"] == "person_arrived"].reset_index(
        drop=True
    )

    for i, left_row in left_events.iterrows():
        left_time = left_row["timestamp_sec"]
        next_arrived = arrived_events[arrived_events["timestamp_sec"] > left_time]
        if not next_arrived.empty:
            arrived_time = next_arrived.iloc[0]["timestamp_sec"]
            gap = arrived_time - left_time
            gaps.append(gap)

    if not gaps:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}

    return {
        "count": len(gaps),
        "mean": np.mean(gaps),
        "median": np.median(gaps),
        "min": np.min(gaps),
        "max": np.max(gaps),
    }


def main():
    args = parse_args()

    if not Path(args.video).exists():
        print(f"Видео файл не найден: {args.video}")
        sys.exit(1)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Не удалось открыть видео: {args.video}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Видео: {args.video}")
    print(f"Разрешение: {width}x{height}, FPS: {fps:.2f}, Кадров: {total_frames}")

    ret, first_frame = cap.read()
    if not ret:
        print("Не удалось прочитать первый кадр")
        sys.exit(1)

    table_roi = None
    if not args.select_roi:
        table_roi = load_roi(args.roi_file)
        if table_roi:
            print(f"ROI загружен из {args.roi_file}: {table_roi}")

    if table_roi is None:
        table_roi = select_roi_interactive(first_frame)
        save_roi(args.roi_file, *table_roi)
        print(f"ROI сохранён в {args.roi_file}: {table_roi}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("Загрузка модели YOLOv8n...")
    model = YOLO("yolov8n.pt")
    print("Модель загружена")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    state = "empty"
    pending_state = None
    pending_count = 0
    last_person_boxes = []

    events = []

    frame_idx = 0
    processed_frames = 0

    print(f"\nОбработка видео (каждый {args.skip_frames}-й кадр)...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = frame_idx / fps

        if frame_idx % args.skip_frames == 0:
            results = model(frame, classes=[0], conf=args.confidence, verbose=False)
            boxes = results[0].boxes.xyxy.cpu().numpy()
            last_person_boxes = [
                (int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in boxes
            ]
            processed_frames += 1

        person_at_table = is_person_at_table(
            last_person_boxes, table_roi, args.overlap_threshold
        )
        detected_state = "occupied" if person_at_table else "empty"

        if detected_state != state:
            if pending_state == detected_state:
                pending_count += 1
            else:
                pending_state = detected_state
                pending_count = 1

            if pending_count >= args.debounce:
                old_state = state
                state = detected_state

                event_type = "person_arrived" if state == "occupied" else "person_left"
                events.append(
                    {
                        "timestamp_sec": current_time,
                        "frame_no": frame_idx,
                        "event": event_type,
                        "prev_state": old_state,
                        "new_state": state,
                    }
                )
                print(
                    f"[{format_time(current_time)}] {old_state.upper()} -> {state.upper()}"
                )

                pending_state = None
                pending_count = 0
        else:
            pending_state = None
            pending_count = 0

        vis_frame = draw_visualization(
            frame, table_roi, state, current_time, last_person_boxes
        )
        out.write(vis_frame)

        frame_idx += 1
        if frame_idx % 100 == 0:
            progress = frame_idx / total_frames * 100
            print(f"Прогресс: {progress:.1f}% ({frame_idx}/{total_frames})", end="\r")

    cap.release()
    out.release()

    print(f"\n\nОбработано кадров: {frame_idx}, YOLO вызовов: {processed_frames}")
    print(f"Выходное видео: {args.output}")

    events_df = pd.DataFrame(events)
    if not events_df.empty:
        events_df.to_csv("events.csv", index=False)
        print(f"События сохранены в events.csv ({len(events_df)} событий)")

        stats = calculate_statistics(events_df)

        with open("report.txt", "w") as f:
            f.write("=== Отчёт по детекции состояния столика ===\n\n")
            f.write(f"Видео: {args.video}\n")
            f.write(f"ROI столика: {table_roi}\n")
            f.write(f"Всего событий: {len(events_df)}\n\n")

            if stats["count"] > 0:
                f.write("Статистика времени между уходом и подходом:\n")
                f.write(f"  Количество интервалов: {stats['count']}\n")
                f.write(f"  Среднее: {stats['mean']:.2f} сек\n")
                f.write(f"  Медиана: {stats['median']:.2f} сек\n")
                f.write(f"  Минимум: {stats['min']:.2f} сек\n")
                f.write(f"  Максимум: {stats['max']:.2f} сек\n")
            else:
                f.write("Недостаточно данных для расчёта статистики\n")

            f.write("\nСобытия:\n")
            for _, row in events_df.iterrows():
                f.write(f"  [{format_time(row['timestamp_sec'])}] {row['event']}\n")

        print(f"Отчёт сохранён в report.txt")

        if stats["count"] > 0:
            print(f"\n=== Статистика ===")
            print(f"Среднее время между уходом и подходом: {stats['mean']:.2f} сек")
    else:
        print("Событий не зафиксировано")

    print("\nГотово!")


if __name__ == "__main__":
    main()
