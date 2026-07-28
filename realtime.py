import argparse
import json
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    MODEL_DIR,
    VIDEO_CLASSIFIER_CONF,
    VIDEO_CLASS_MARGIN,
    VIDEO_CROP_PADDING,
    VIDEO_DETECTOR_CONF,
    VIDEO_DIRECT_DETECTOR_CONF,
    VIDEO_EMA_ALPHA,
    VIDEO_MIN_CROP_SIZE,
    VIDEO_MIN_TRACK_FRAMES,
    VIDEO_TRACK_TTL,
)

COARSE_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}

# El detector resuelve la categoría gruesa. El clasificador fino sólo compite
# entre categorías plausibles. SUV ahora existe explícitamente.
COARSE_TO_FINE = {
    "car": {"car", "suv", "pickup", "van"},
    "truck": {"truck", "pickup", "van"},
    "bus": {"bus"},
    "motorcycle": {"motorcycle"},
}

# Bus y moto son suficientemente específicos en COCO. Truck NO se toma directo
# porque una pickup puede aparecer como truck y queremos darle oportunidad al
# clasificador fino de corregirla.
DIRECT_YOLO_LABELS = {
    "motorcycle": "motorcycle",
    "bus": "bus",
}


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
    img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    img = (img - mean) / std
    return np.transpose(img, (2, 0, 1))


def load_classifier():
    onnx_path = MODEL_DIR / "vehicle_classifier.onnx"
    classes_path = MODEL_DIR / "classes.json"
    if not onnx_path.exists() or not classes_path.exists():
        raise FileNotFoundError(
            "Falta el modelo ONNX o classes.json. Ejecutá: python export_onnx.py"
        )

    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    with open(classes_path, "r", encoding="utf-8") as f:
        classes = json.load(f)

    if "suv" not in classes:
        raise RuntimeError(
            "El ONNX actual no contiene la clase 'suv'. Reentrená y ejecutá "
            "python export_onnx.py antes de usar esta versión de realtime.py."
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


def constrain_probs(probs, coarse_name, class_names):
    allowed = COARSE_TO_FINE.get(coarse_name)
    if not allowed:
        return probs.copy()

    constrained = probs.copy()
    for idx, class_name in enumerate(class_names):
        if class_name not in allowed:
            constrained[idx] = 0.0
    return constrained


def update_track(states, track_id, probs, frame_number, alpha):
    previous = states.get(track_id)
    if previous is None:
        state = TrackState(probs.copy(), 1, frame_number)
    else:
        state = TrackState(
            (alpha * probs) + ((1.0 - alpha) * previous.probs),
            previous.observations + 1,
            frame_number,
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


def draw_label(frame, x1, y1, x2, y2, text):
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    cv2.putText(
        frame,
        text,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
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
    parser.add_argument("--direct-det-conf", type=float, default=VIDEO_DIRECT_DETECTOR_CONF)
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
                0.65,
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

        result = detector.track(
            source=frame,
            persist=True,
            tracker=args.tracker,
            conf=args.det_conf,
            imgsz=args.imgsz,
            device=detector_device,
            verbose=False,
        )[0]

        pending = []
        crops = []

        if result.boxes is not None:
            for box_index, box in enumerate(result.boxes):
                coarse_id = int(box.cls.item())
                coarse_name = str(result.names[coarse_id]).lower()
                detector_conf = float(box.conf.item())
                if coarse_name not in COARSE_VEHICLE_CLASSES:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = expand_box(
                    x1, y1, x2, y2,
                    frame.shape[1], frame.shape[0],
                    args.crop_padding,
                )
                if x2 - x1 < args.min_crop_size or y2 - y1 < args.min_crop_size:
                    continue

                if box.id is not None:
                    track_id = int(box.id.item())
                else:
                    track_id = -(frame_number * 10000 + box_index + 1)

                direct_label = DIRECT_YOLO_LABELS.get(coarse_name)
                if direct_label and detector_conf >= args.direct_det_conf:
                    text = f"{direct_label} {detector_conf:.0%}"
                    if args.debug:
                        text += f" | yolo={coarse_name} id={track_id}"
                    draw_label(frame, x1, y1, x2, y2, text)
                    continue

                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                crops.append(preprocess_crop(crop))
                pending.append((x1, y1, x2, y2, coarse_name, detector_conf, track_id))

        if crops:
            batch = np.stack(crops, axis=0).astype(np.float32)
            classifier.setInput(batch)
            logits = classifier.forward()
            batch_probs = softmax(logits)

            for item, probs in zip(pending, batch_probs):
                x1, y1, x2, y2, coarse_name, detector_conf, track_id = item
                constrained = constrain_probs(probs, coarse_name, class_names)
                state = update_track(
                    track_states, track_id, constrained, frame_number, args.ema_alpha
                )
                label, confidence, margin = choose_label(
                    state.probs, class_names, args.class_conf, args.class_margin
                )
                if state.observations < args.min_track_frames:
                    label = "unknown"

                text = f"? {confidence:.0%}" if label == "unknown" else f"{label} {confidence:.0%}"
                if args.debug:
                    text += (
                        f" | yolo={coarse_name} {detector_conf:.0%}"
                        f" id={track_id} n={state.observations} m={margin:.0%}"
                    )
                draw_label(frame, x1, y1, x2, y2, text)

        cleanup_tracks(track_states, frame_number, args.track_ttl)

        elapsed = max(time.perf_counter() - start, 1e-6)
        fps = 1.0 / elapsed
        fps_ema = fps if fps_ema == 0 else (0.9 * fps_ema + 0.1 * fps)
        cv2.putText(
            frame,
            f"FPS: {fps_ema:.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        display_frame = frame.copy()
        cv2.imshow("Vehicle type classifier", display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            paused = True

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
