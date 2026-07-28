from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CUSTOM_DIR = DATA_DIR / "custom"
MODEL_DIR = ROOT / "models"

IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42

# Clasificador fino. Bus, truck y motorcycle los resuelve YOLO.
FINE_CLASSES = [
    "car",
    "pickup",
    "suv",
    "van",
]

# Dataset base liviano.
DEFAULT_MAX_PER_CLASS = 1000
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Entrenamiento en dos fases.
HEAD_EPOCHS = 4
HEAD_LEARNING_RATE = 3e-4
FINETUNE_MAX_EPOCHS = 15
FINETUNE_LEARNING_RATE = 2e-5
CLASSIFIER_LR_MULTIPLIER = 3.0
UNFREEZE_LAST_BLOCKS = 3

WEIGHT_DECAY = 1e-3
LABEL_SMOOTHING = 0.02
DROPOUT = 0.35
EARLY_STOPPING_PATIENCE = 4
EARLY_STOPPING_MIN_DELTA = 1e-3
GRAD_CLIP_NORM = 1.0

# Calibración de confianza usando validation (no test).
TARGET_CLASS_PRECISION = 0.90
MIN_CLASS_THRESHOLD = 0.50
MAX_CLASS_THRESHOLD = 0.95
THRESHOLD_STEP = 0.01
MIN_CALIBRATION_PREDICTIONS = 12

# Video / tracking.
VIDEO_DETECTOR_CONF = 0.35
VIDEO_CLASSIFIER_CONF = 0.55
VIDEO_CLASS_MARGIN = 0.10
VIDEO_CLASS_MARGIN_OVERRIDES = {
    # El test mostró muchos SUV/car falsamente enviados a pickup.
    "pickup": 0.18,
}
VIDEO_EMA_ALPHA = 0.30
VIDEO_MIN_TRACK_FRAMES = 2
VIDEO_EARLY_CONF = 0.80
VIDEO_TRACK_TTL = 60
VIDEO_CROP_PADDING = 0.06
VIDEO_MIN_CROP_SIZE = 40

# Si YOLO dice truck, solo permitimos que EfficientNet lo corrija a
# pickup/van cuando la evidencia es muy fuerte.
TRUCK_OVERRIDE_CONF = 0.84
TRUCK_OVERRIDE_MARGIN = 0.28
