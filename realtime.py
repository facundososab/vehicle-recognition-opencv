import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    MODEL_DIR,
    TRUCK_OVERRIDE_CONF,
    TRUCK_OVERRIDE_MARGIN,
    VIDEO_CLASSIFIER_CONF,
    VIDEO_CLASSIFY_MIN_SIZE,
    VIDEO_CLASS_MARGIN,
    VIDEO_CROP_PADDING,
    VIDEO_DETECTOR_CONF,
    VIDEO_EARLY_CONF,
    VIDEO_EMA_ALPHA,
    VIDEO_MIN_CROP_SIZE,
    VIDEO_MIN_TRACK_FRAMES,
    VIDEO_TRACK_TTL,
)

DETECTOR_CLASSES = {"car", "truck", "bus", "motorcycle"}
EXPECTED_FINE_CLASSES = {"car", "pickup", "suv", "van"}
DIRECT_YOLO = {"bus", "motorcycle"}


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    coarse: str
    detector_conf: float
    track_id: int
    tier: str = "fine"


@dataclass
class TrackState:
    probs: np.ndarray
    observations: int
    last_seen_frame: int


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def preprocess_crop(crop_bgr: np.ndarray) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    # OJO: cv2 y torchvision NO coinciden bit a bit (INTER_AREA/INTER_CUBIC != bilinear de Pillow + antialias). Acá replicamos SOLO la GEOMETRÍA de eval_transform: escala lado menor + center crop. No "arreglar" para lograr paridad exacta de píxel. Interpolación: downscale (scale < 1) -> INTER_AREA; upscale (scale > 1) -> INTER_CUBIC (más nítido a 5-6x).
    scale = IMG_SIZE / min(h, w)
    # OJO: round() en AMBOS ejes es OBLIGATORIO. int() es un bug latente de
    # underflow: para h=4105 el lado escalado da 259.9999... -> int()=259 < 260
    # -> y0=-1 -> crop silenciosamente corrupto. No "optimizar".
    new_w = round(w * scale)
    new_h = round(h * scale)
    if scale < 1.0:
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    y0 = (new_h - IMG_SIZE) // 2
    x0 = (new_w - IMG_SIZE) // 2
    img = img[y0:y0 + IMG_SIZE, x0:x0 + IMG_SIZE]
    img = img.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    img = (img - mean) / std
    return np.transpose(img, (2, 0, 1))


def load_classifier(onnx_path: Path | None = None, classes_path: Path | None = None):
    onnx_path = onnx_path or MODEL_DIR / "vehicle_classifier.onnx"
    classes_path = classes_path or MODEL_DIR / "classes.json"

    if not onnx_path.exists() or not classes_path.exists():
        raise FileNotFoundError(
            "Falta vehicle_classifier.onnx o classes.json. "
            "Ejecutá: python export_onnx.py"
        )

    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    with classes_path.open("r", encoding="utf-8") as file:
        classes = json.load(file)

    if set(classes) != EXPECTED_FINE_CLASSES:
        raise RuntimeError(
            "Este realtime.py espera un clasificador de 4 clases: "
            "car, pickup, suv, van. Reentrená y exportá el modelo nuevo. "
            f"Encontradas: {classes}"
        )

    return net, classes


def parse_source(value: str):
    return int(value) if value.isdigit() else value


def expand_box(x1, y1, x2, y2, frame_width, frame_height, padding):
    width = x2 - x1
    height = y2 - y1
    pad_x = int(width * padding)
    pad_y = int(height * padding)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(frame_width, x2 + pad_x),
        min(frame_height, y2 + pad_y),
    )


def classify_tier(
    min_side: int,
    min_crop_size: int = VIDEO_MIN_CROP_SIZE,
    classify_min_size: int = VIDEO_CLASSIFY_MIN_SIZE,
) -> str:
    """Nivel de la detección según el lado menor del crop expandido.
    "drop" | "coarse" | "fine". classify_min_size <= min_crop_size
    se interpreta como "sin floor de clasificación" (rollback: todo fine)."""
    if classify_min_size <= min_crop_size:        # config rota o 0 -> rollback
        return "drop" if min_side < min_crop_size else "fine"
    if min_side < min_crop_size:
        return "drop"
    if min_side < classify_min_size:
        return "coarse"
    return "fine"


def update_track(states, track_id, probs, frame_number, alpha):
    previous = states.get(track_id)
    if previous is None:
        state = TrackState(probs.copy(), 1, frame_number)
    else:
        state = TrackState(
            probs=(alpha * probs) + ((1.0 - alpha) * previous.probs),
            observations=previous.observations + 1,
            last_seen_frame=frame_number,
        )
    states[track_id] = state
    return state


def choose_label(probs, class_names, min_confidence, min_margin):
    order = np.argsort(probs)[::-1]
    best_idx = int(order[0])
    second_idx = int(order[1]) if len(order) > 1 else best_idx
    confidence = float(probs[best_idx])
    second = float(probs[second_idx]) if second_idx != best_idx else 0.0
    margin = confidence - second

    if confidence < min_confidence or margin < min_margin:
        return "unknown", confidence, margin
    return class_names[best_idx], confidence, margin


def cleanup_tracks(states, frame_number, ttl):
    stale = [
        track_id
        for track_id, state in states.items()
        if frame_number - state.last_seen_frame > ttl
    ]
    for track_id in stale:
        del states[track_id]


def draw_label(frame, detection: Detection, text: str):
    cv2.rectangle(
        frame,
        (detection.x1, detection.y1),
        (detection.x2, detection.y2),
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        text,
        (detection.x1, max(20, detection.y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--detector", default="yolo26n.pt")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--det-conf", type=float, default=VIDEO_DETECTOR_CONF)
    parser.add_argument("--class-conf", type=float, default=VIDEO_CLASSIFIER_CONF)
    parser.add_argument("--class-margin", type=float, default=VIDEO_CLASS_MARGIN)
    parser.add_argument("--ema-alpha", type=float, default=VIDEO_EMA_ALPHA)
    parser.add_argument("--min-track-frames", type=int, default=VIDEO_MIN_TRACK_FRAMES)
    parser.add_argument("--track-ttl", type=int, default=VIDEO_TRACK_TTL)
    parser.add_argument("--crop-padding", type=float, default=VIDEO_CROP_PADDING)
    parser.add_argument("--min-crop-size", type=int, default=VIDEO_MIN_CROP_SIZE)
    parser.add_argument("--classify-min-size", type=int, default=VIDEO_CLASSIFY_MIN_SIZE)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    classifier, class_names = load_classifier()
    detector = YOLO(args.detector)
    detector_device = "mps" if torch.backends.mps.is_available() else "cpu"

    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente: {args.source}")

    track_states: dict[int, TrackState] = {}
    frame_number = 0
    fps_ema = 0.0
    paused = False
    step_frame = False
    display_frame = None

    while True:
        should_process = not paused or step_frame or display_frame is None

        if not should_process:
            shown = display_frame.copy()
            cv2.putText(
                shown,
                "PAUSA | ESPACIO: continuar | N: siguiente frame | Q: salir",
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Vehicle type classifier", shown)
            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = False
            elif key == ord("n"):
                step_frame = True
            continue

        ok, frame = cap.read()
        if not ok:
            break

        step_frame = False
        frame_number += 1
        start = time.perf_counter()
        frame_h, frame_w = frame.shape[:2]

        result = detector.track(
            source=frame,
            persist=True,
            tracker=args.tracker,
            conf=args.det_conf,
            imgsz=args.imgsz,
            device=detector_device,
            verbose=False,
        )[0]

        detections: list[Detection] = []
        boxes = result.boxes

        if boxes is not None:
            for index in range(len(boxes)):
                cls_idx = int(boxes.cls[index].item())
                coarse = result.names[cls_idx]
                if coarse not in DETECTOR_CLASSES:
                    continue

                detector_conf = float(boxes.conf[index].item())
                xyxy = boxes.xyxy[index].tolist()
                x1, y1, x2, y2 = map(int, xyxy)
                x1, y1, x2, y2 = expand_box(
                    x1, y1, x2, y2, frame_w, frame_h, args.crop_padding
                )

                min_side = min(x2 - x1, y2 - y1)
                tier = classify_tier(min_side, args.min_crop_size, args.classify_min_size)
                if tier == "drop":
                    continue

                if boxes.id is not None:
                    track_id = int(boxes.id[index].item())
                else:
                    track_id = -(index + 1)

                detections.append(
                    Detection(x1, y1, x2, y2, coarse, detector_conf, track_id, tier=tier)
                )

        # Bus/moto salen directo. Car y truck pasan por el clasificador fino
        # SOLO si la detección está en el tier "fine" (>= floor de clasificación).
        fine_indices = [
            i for i, detection in enumerate(detections)
            if detection.coarse in {"car", "truck"} and detection.tier == "fine"
        ]
        fine_probs: dict[int, np.ndarray] = {}

        if fine_indices:
            batch = []
            valid_indices = []
            for i in fine_indices:
                d = detections[i]
                crop = frame[d.y1:d.y2, d.x1:d.x2]
                if crop.size == 0:
                    continue
                batch.append(preprocess_crop(crop))
                valid_indices.append(i)

            if batch:
                classifier.setInput(np.stack(batch, axis=0))
                logits = classifier.forward()
                probs_batch = softmax(logits)
                for i, probs in zip(valid_indices, probs_batch):
                    fine_probs[i] = probs

        for index, detection in enumerate(detections):
            if detection.coarse in DIRECT_YOLO:
                label = detection.coarse
                confidence = detection.detector_conf
                margin = 1.0
                observations = 1
            elif detection.tier == "coarse":
                # Fallback coarse: el label del detector, sin clasificador fino.
                # Sin EMA, sin early gate, sin min-track-frames: se dibuja ya.
                label = "truck" if detection.coarse == "truck" else "car"
                confidence = detection.detector_conf
                margin = 1.0
                observations = 1
            else:
                probs = fine_probs.get(index)
                if probs is None:
                    continue

                state = update_track(
                    track_states,
                    detection.track_id,
                    probs,
                    frame_number,
                    args.ema_alpha,
                )
                observations = state.observations
                fine_label, fine_conf, margin = choose_label(
                    state.probs,
                    class_names,
                    args.class_conf,
                    args.class_margin,
                )

                if observations < args.min_track_frames and fine_conf < VIDEO_EARLY_CONF:
                    fine_label = "unknown"

                if detection.coarse == "car":
                    label = fine_label
                    confidence = fine_conf
                else:
                    # YOLO=truck. Sólo corregimos a pickup/van si EfficientNet
                    # está muy seguro; SUV/car no deberían reemplazar un truck.
                    if (
                        fine_label in {"pickup", "van"}
                        and fine_conf >= TRUCK_OVERRIDE_CONF
                        and margin >= TRUCK_OVERRIDE_MARGIN
                    ):
                        label = fine_label
                        confidence = fine_conf
                    else:
                        label = "truck"
                        confidence = detection.detector_conf

            if args.debug:
                text = (
                    f"{label} {confidence:.0%} | yolo={detection.coarse} "
                    f"{detection.detector_conf:.0%} id={detection.track_id} "
                    f"n={observations} m={margin:.0%}"
                )
            else:
                text = f"{label} {confidence:.0%}"

            draw_label(frame, detection, text)

        cleanup_tracks(track_states, frame_number, args.track_ttl)

        elapsed = max(time.perf_counter() - start, 1e-6)
        instant_fps = 1.0 / elapsed
        fps_ema = instant_fps if fps_ema == 0.0 else (0.15 * instant_fps + 0.85 * fps_ema)

        cv2.putText(
            frame,
            f"FPS {fps_ema:.1f} | SPACE pausa | N frame | Q salir",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        display_frame = frame.copy()
        cv2.imshow("Vehicle type classifier", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord(" "):
            paused = True

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
