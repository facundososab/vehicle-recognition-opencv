from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CUSTOM_DIR = DATA_DIR / "custom"
CUSTOM_RAW_DIR = DATA_DIR / "custom_raw"
MODEL_DIR = ROOT / "models"

IMG_SIZE = 260  # resolución nativa de EfficientNet-B2 (antes 224 para B0)
BATCH_SIZE = 16
MAX_EPOCHS = 25
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-3
LABEL_SMOOTHING = 0.05
DROPOUT = 0.35
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_MIN_DELTA = 1e-3
SEED = 42

# Clasificador fino. Bus, truck y motorcycle los resuelve YOLO.
FINE_CLASSES = [
    "car",
    "pickup",
    "suv",
    "van",
]

DEFAULT_MAX_PER_CLASS = 1000
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Video / tracking.
VIDEO_DETECTOR_CONF = 0.35
VIDEO_CLASSIFIER_CONF = 0.50        # recalibrado 2026-08-03 (sweep T11: python evaluate_realtime_crops.py --sweep) → unknown <30% en >=80px
VIDEO_CLASS_MARGIN = 0.15           # recalibrado 2026-08-03 (mismo sweep) → margen top1-top2
VIDEO_EMA_ALPHA = 0.20              # bajado de 0.30 → más peso al historial del track (menos ruido)
VIDEO_MIN_TRACK_FRAMES = 3          # subido de 2 → espera más frames antes de mostrar etiqueta
VIDEO_EARLY_CONF = 0.80             # recalibrado 2026-08-03 (mismo sweep) → early pass >=25% en >=floor
VIDEO_TRACK_TTL = 60
VIDEO_CROP_PADDING = 0.06
VIDEO_MIN_CROP_SIZE = 40
VIDEO_CLASSIFY_MIN_SIZE = 80        # NUEVO: floor de clasificación fina (lado menor, px).
                                  # Invariante: > VIDEO_MIN_CROP_SIZE. 0 => rollback (todo fine).

# Si YOLO dice truck, solo permitimos que EfficientNet lo corrija a
# pickup/van cuando la evidencia es muy fuerte.
TRUCK_OVERRIDE_CONF = 0.82
TRUCK_OVERRIDE_MARGIN = 0.25

# Fine-tuning.
FINETUNE_LR = 5e-5
FINETUNE_MAX_EPOCHS = 15
FINETUNE_FREEZE_BACKBONE_EPOCHS = 2
CUSTOM_WEIGHT = 1.0

# Extracción de crops desde video.
EXTRACT_MAX_PER_TRACK = 6
EXTRACT_MIN_FRAME_GAP = 5
EXTRACT_MIN_HIST_DIST = 0.3
