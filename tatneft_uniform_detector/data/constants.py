from enum import Enum
from pathlib import Path


class TransformConstants(Enum):
    BORDER_FILL_RGB = (124, 116, 104)
    DEFAULT_GRAYSCALE_PROB = 0.25


class DataConstants(Enum):
    METADATA_FILENAME = "metadata.csv"
    IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    DEFAULT_BATCH_SIZE = 48
    DEFAULT_NUM_WORKERS = 4
    DEFAULT_SEED = 67


class DownloadConstants(Enum):
    DEFAULT_REPO_ID = "levgik/Tatneft-uniform"
    DEFAULT_REVISION = "25e01941525bc8d10b23bbad4ee000fc4796eb40"
    DEFAULT_OUTPUT_DIR = Path("data")
    DATASET_REPO_TYPE = "dataset"
    DVC_DIR = Path(".dvc")
