import argparse
import json
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, MODEL_DIR

COARSE_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}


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

    img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
    return img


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

    return net, classes


def parse_source(value: str):
    return int(value) if value.isdigit() else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="0",
        help="0 para webcam o ruta a un video, por ejemplo videos/transito.mp4",
    )
    parser.add_argument("--detector", default="yolo26n.pt")
    parser.add_argument("--det-conf", type=float, default=0.35)
    parser.add_argument("--class-conf", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    classifier, class_names = load_classifier()
    detector = YOLO(args.detector)
    detector_device = "mps" if torch.backends.mps.is_available() else "cpu"

    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente: {args.source}")

    fps_ema = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        start = time.perf_counter()

        result = detector.predict(
            source=frame,
            conf=args.det_conf,
            imgsz=args.imgsz,
            device=detector_device,
            verbose=False,
        )[0]

        valid_boxes = []
        crops = []

        if result.boxes is not None:
            for box in result.boxes:
                coarse_id = int(box.cls.item())
                coarse_name = str(result.names[coarse_id]).lower()
                if coarse_name not in COARSE_VEHICLE_CLASSES:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)

                if x2 - x1 < 32 or y2 - y1 < 32:
                    continue

                crop = frame[y1:y2, x1:x2]
                crops.append(preprocess_crop(crop))
                valid_boxes.append((x1, y1, x2, y2, coarse_name))

        predictions = []
        if crops:
            batch = np.stack(crops, axis=0).astype(np.float32)
            classifier.setInput(batch)
            logits = classifier.forward()
            probs = softmax(logits)

            for p in probs:
                idx = int(np.argmax(p))
                confidence = float(p[idx])
                label = class_names[idx] if confidence >= args.class_conf else "unknown"
                predictions.append((label, confidence))

        for (x1, y1, x2, y2, coarse_name), (label, confidence) in zip(
            valid_boxes, predictions
        ):
            if label == "unknown":
                text = f"{coarse_name} / ? ({confidence:.0%})"
            else:
                text = f"{label} {confidence:.0%}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
            cv2.putText(
                frame,
                text,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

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

        cv2.imshow("Vehicle type classifier", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
