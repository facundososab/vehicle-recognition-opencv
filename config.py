from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CUSTOM_DIR = DATA_DIR / "custom"
MODEL_DIR = ROOT / "models"

IMG_SIZE = 224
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
VIDEO_CLASSIFIER_CONF = 0.55
VIDEO_CLASS_MARGIN = 0.10
VIDEO_EMA_ALPHA = 0.30
VIDEO_MIN_TRACK_FRAMES = 2
VIDEO_EARLY_CONF = 0.80
VIDEO_TRACK_TTL = 60
VIDEO_CROP_PADDING = 0.06
VIDEO_MIN_CROP_SIZE = 40

# Si YOLO dice truck, solo permitimos que EfficientNet lo corrija a
# pickup/van cuando la evidencia es muy fuerte.
TRUCK_OVERRIDE_CONF = 0.82
TRUCK_OVERRIDE_MARGIN = 0.25
