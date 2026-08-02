import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

import config
from realtime import load_classifier, preprocess_crop, softmax


@dataclass
class TrackInfo:
    count: int = 0
    last_frame: int = -1
    last_hist: Optional[np.ndarray] = None


def expand_box(
    x1: int, y1: int, x2: int, y2: int,
    frame_w: int, frame_h: int, padding: float,
) -> tuple[int, int, int, int]:
    """Expande la bounding box por un porcentaje dado."""
    w = x2 - x1
    h = y2 - y1
    pad_w = int(w * padding)
    pad_h = int(h * padding)
    
    nx1 = max(0, x1 - pad_w)
    ny1 = max(0, y1 - pad_h)
    nx2 = min(frame_w, x2 + pad_w)
    ny2 = min(frame_h, y2 + pad_h)
    return nx1, ny1, nx2, ny2


def compute_histogram(crop_bgr: np.ndarray) -> np.ndarray:
    """Calcula y normaliza el histograma HSV de la imagen."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Usar canales Hue y Saturation
    hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def is_diverse(
    track_info: TrackInfo, 
    current_frame: int, 
    current_hist: np.ndarray, 
    min_gap: int, 
    min_dist: float
) -> bool:
    """Verifica si el recorte actual es lo suficientemente distinto al anterior."""
    if track_info.count == 0:
        return True
        
    if (current_frame - track_info.last_frame) < min_gap:
        return False
        
    if track_info.last_hist is not None:
        # Distancia de Bhattacharyya (0 significa idénticos, 1 totalmente distintos)
        dist = cv2.compareHist(track_info.last_hist, current_hist, cv2.HISTCMP_BHATTACHARYYA)
        if dist < min_dist:
            return False
            
    return True


def get_label_from_key(key: int) -> Optional[str]:
    """Mapea la tecla presionada a la clase de vehículo o acción."""
    key_char = chr(key & 0xFF).lower() if key != -1 else ''
    
    if key_char == 'c': return "car"
    if key_char == 's': return "suv"
    if key_char == 'p': return "pickup"
    if key_char == 'v': return "van"
    if key_char == 'x': return "skip"
    if key_char == 'q': return "quit"
    
    # Manejar el caso especial de ESC
    if key == 27: return "quit"
    
    return None


def main():
    parser = argparse.ArgumentParser(description="Extractor interactivo de recortes de vehículos")
    parser.add_argument("--source", type=str, required=True, help="Ruta al video origen")
    parser.add_argument("--detector", type=str, default="yolo26n.pt", help="Modelo YOLO para detección")
    parser.add_argument("--output-dir", type=str, default=str(config.CUSTOM_RAW_DIR), help="Directorio de salida")
    parser.add_argument("--det-conf", type=float, default=config.VIDEO_DETECTOR_CONF, help="Confianza mínima de detección")
    parser.add_argument("--crop-padding", type=float, default=config.VIDEO_CROP_PADDING, help="Padding para los recortes")
    parser.add_argument("--min-crop-size", type=int, default=config.VIDEO_MIN_CROP_SIZE, help="Tamaño mínimo de recorte")
    parser.add_argument("--max-per-track", type=int, default=config.EXTRACT_MAX_PER_TRACK, help="Máximo de recortes por track")
    parser.add_argument("--min-frame-gap", type=int, default=config.EXTRACT_MIN_FRAME_GAP, help="Mínimo de frames entre recortes")
    parser.add_argument("--min-hist-dist", type=float, default=config.EXTRACT_MIN_HIST_DIST, help="Distancia mínima de histograma")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamaño de imagen para YOLO")
    parser.add_argument("--max-frames", type=int, default=0, help="Máximo de frames a procesar (0=todos)")
    parser.add_argument("--assist", action="store_true",
                        help="Etiquetado asistido: muestra la sugerencia del clasificador fino "
                             "(Enter/Espacio acepta, c/s/p/v corrige)")
    parser.add_argument("--onnx", type=Path, default=None,
                        help="ONNX del clasificador fino (default: models/vehicle_classifier.onnx)")
    parser.add_argument("--classes", type=Path, default=None,
                        help="JSON con las clases finas (default: models/classes.json)")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    video_name = Path(args.source).stem  # ej: "video_prueba", "buenos-aires"
    # Crear directorios para cada clase
    for cls in config.FINE_CLASSES:
        (output_dir / cls).mkdir(parents=True, exist_ok=True)
        
    print(f"Cargando modelo YOLO: {args.detector}")
    detector = YOLO(args.detector)

    # Clasificador fino para etiquetado asistido (opcional, solo con --assist).
    assist_net = None
    assist_names = None
    if args.assist:
        try:
            assist_net, assist_names = load_classifier(args.onnx, args.classes)
            print("Asistencia activada: Enter/Espacio acepta la sugerencia del clasificador fino.")
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"AVISO: no se pudo cargar el clasificador para asistir: {exc}")
            print("Se continúa en modo manual (c/s/p/v).")
    
    # Solo nos interesan car y truck; bus/motorcycle los resuelve YOLO.
    allowed_coarse = {"car", "truck"}
    
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el video {args.source}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Frames totales en el video: {total_frames}")

    track_history: dict[int, TrackInfo] = {}
    class_counts: Counter[str] = Counter()
    
    frame_idx = 0
    quit_requested = False
    
    # Nombre de ventana principal
    main_win = "Video (Presione 'q' para salir)"
    crop_win = "Etiquetar recorte"
    
    print("\nIniciando procesamiento. Controles durante la extracción:")
    print("c: car | s: suv | p: pickup | v: van | x: ignorar | q: salir")
    if args.assist:
        print("Modo asistido: Enter/Espacio = aceptar la sugerencia del clasificador.")
    
    while cap.isOpened() and not quit_requested:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_idx += 1
        if args.max_frames > 0 and frame_idx > args.max_frames:
            break
            
        img_h, img_w = frame.shape[:2]
        
        # Rastrear objetos
        results = detector.track(
            source=frame,
            persist=True,
            conf=args.det_conf,
            imgsz=args.imgsz,
            verbose=False,
            tracker="bytetrack.yaml",
        )
        
        display_frame = frame.copy()
        
        if results and results[0].boxes is not None:
            boxes_obj = results[0].boxes
            if boxes_obj.id is None:
                cv2.imshow(main_win, display_frame)
                if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                    break
                continue

            for idx in range(len(boxes_obj)):
                cls_idx = int(boxes_obj.cls[idx].item())
                coarse = results[0].names[cls_idx]
                if coarse not in allowed_coarse:
                    continue

                track_id = int(boxes_obj.id[idx].item())
                xyxy = boxes_obj.xyxy[idx].tolist()
                x1, y1, x2, y2 = map(int, xyxy)
                # Inicializar historial de track si no existe
                if track_id not in track_history:
                    track_history[track_id] = TrackInfo()
                
                info = track_history[track_id]
                
                # Saltar si ya alcanzamos el máximo
                if info.count >= args.max_per_track:
                    continue

                nx1, ny1, nx2, ny2 = expand_box(
                    x1, y1, x2, y2, img_w, img_h, args.crop_padding,
                )
                
                # Verificar tamaño mínimo
                if (nx2 - nx1) < args.min_crop_size or (ny2 - ny1) < args.min_crop_size:
                    continue
                    
                crop = frame[ny1:ny2, nx1:nx2]
                
                # Calcular histograma y verificar diversidad
                hist = compute_histogram(crop)
                
                if is_diverse(info, frame_idx, hist, args.min_frame_gap, args.min_hist_dist):
                    # Dibujar bounding box en el frame principal para contexto
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(display_frame, f"ID: {track_id}", (x1, max(0, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    # Mostrar video principal
                    cv2.imshow(main_win, display_frame)
                    
                    # Mostrar recorte para etiquetar
                    crop_display = cv2.resize(crop, (300, 300))

                    # Sugerencia del clasificador fino (etiquetado asistido).
                    # Se calcula con la MISMA ruta desplegada que realtime.py
                    # (preprocess_crop + cv2.dnn + softmax). Es solo una
                    # sugerencia: el humano decide, Enter/Espacio la acepta.
                    sug_cls = None
                    if assist_net is not None:
                        try:
                            inp = preprocess_crop(crop)
                            assist_net.setInput(inp[None])  # cv2.dnn necesita el eje batch
                            probs = softmax(assist_net.forward())
                            idx = int(probs.argmax())
                            sug_cls = assist_names[idx]
                            sug_conf = float(probs[idx])
                            print(f"[assist] sugerencia: {sug_cls} ({sug_conf:.0%}) — Enter acepta, "
                                  f"c/s/p/v corrige", flush=True)
                            cv2.putText(
                                crop_display, f"Sugerencia: {sug_cls} ({sug_conf:.0%})",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                            )
                            cv2.putText(
                                crop_display, "Enter=aceptar  c/s/p/v=corregir  x=skip  q=salir",
                                (8, 292), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                            )
                        except Exception as exc:
                            print(f"[assist] ERROR calculando la sugerencia: {type(exc).__name__}: {exc}",
                                  flush=True)
                            sug_cls = None  # si la inferencia falla, seguimos manual

                    cv2.imshow(crop_win, crop_display)

                    # Esperar tecla
                    while True:
                        key = cv2.waitKey(0)
                        if sug_cls is not None and key in (13, 32):  # Enter o Espacio
                            label = sug_cls
                            break
                        label = get_label_from_key(key)

                        if label:
                            break
                            
                    # Cerrar ventana de recorte
                    try:
                        cv2.destroyWindow(crop_win)
                    except:
                        pass
                    
                    if label == "quit":
                        quit_requested = True
                        break
                    elif label != "skip":
                        # Guardar imagen
                        class_counts[label] += 1
                        info.count += 1
                        info.last_frame = frame_idx
                        info.last_hist = hist
                        
                        track_dir = output_dir / label / f"{video_name}_track_{track_id:04d}"
                        track_dir.mkdir(parents=True, exist_ok=True)
                        
                        save_path = track_dir / f"crop_frame{frame_idx:06d}.jpg"
                        cv2.imwrite(str(save_path), crop)
                        print(f"[{video_name}] Guardado {label}: track {track_id}, frame {frame_idx}")
                        
        # Mostrar el frame principal si no estamos interrumpiendo para etiquetar
        # (Esto actualiza la vista con las cajas)
        cv2.imshow(main_win, display_frame)
        key = cv2.waitKey(1)
        label = get_label_from_key(key)
        if label == "quit":
            break

    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*40)
    print("RESUMEN DE EXTRACCIÓN")
    print("="*40)
    total_saved = sum(class_counts.values())
    for cls in config.FINE_CLASSES:
        print(f"  {cls:8s}: {class_counts[cls]} recortes")
    print(f"  Total guardados: {total_saved}")
    print(f"  Tracks procesados: {len(track_history)}")
    print(f"  Directorio de salida: {output_dir}")
    print("=" * 40)


if __name__ == "__main__":
    main()
