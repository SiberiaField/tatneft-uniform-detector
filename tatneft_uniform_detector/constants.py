import numpy as np

from pathlib import Path
from enum import Enum


class ClassificationConstants(Enum):
    CLASS_NAMES = ("no_uniform", "in_uniform")
    CLASS_TO_LABEL = {"no_uniform": 0, "in_uniform": 1}
    DEFAULT_NUM_CLASSES = 1
    DEFAULT_IMAGE_SIZE = 224


class TrainConstants(Enum):
    VAL_SPLITS = ("grayscale", "color")


class InferenceConstants(Enum):
    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    DEFAULT_THRESHOLD = 0.5
    DEFAULT_BATCH_SIZE = 32


class MetricsConstants(Enum):
    DEFAULT_THRESHOLD = 0.5
    DEFAULT_CONFIDENCE_LEVEL = 0.95
    DEFAULT_BOOTSTRAPS = 1000
    DEFAULT_RANDOM_STATE = 67


class ConfigConstanst(Enum):
    DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
    DEFAULT_CONFIG_NAME = "config"
