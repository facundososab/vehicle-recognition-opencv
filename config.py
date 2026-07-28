from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DOWNLOAD_DIR = DATA_DIR / "downloads"
RAW_DIR = DATA_DIR / "raw"              # MIO-TCD original
BMD45_DIR = DATA_DIR / "bmd45_crops"    # crops extraídos por streaming
CUSTOM_DIR = DATA_DIR / "custom"         # hard examples opcionales
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-2
SEED = 42

# Orden alfabético para coincidir con torchvision.datasets.ImageFolder.
CLASSES = [
    "bus",
    "car",
    "motorcycle",
    "pickup",
    "suv",
    "truck",
    "van",
]

# 1200 x 7 = hasta 8400 imágenes, una escala cómoda para el M1 Pro.
DEFAULT_MAX_PER_CLASS = 1200
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Inferencia de video.
VIDEO_DETECTOR_CONF = 0.35
VIDEO_CLASSIFIER_CONF = 0.55
VIDEO_CLASS_MARGIN = 0.10
VIDEO_EMA_ALPHA = 0.30
VIDEO_MIN_TRACK_FRAMES = 3
VIDEO_TRACK_TTL = 60
VIDEO_CROP_PADDING = 0.05
VIDEO_MIN_CROP_SIZE = 40
VIDEO_DIRECT_DETECTOR_CONF = 0.65
