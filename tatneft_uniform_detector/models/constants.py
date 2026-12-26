from enum import Enum


class EfficientNetConstants(Enum):
    IMAGENET_MEAN_UINT8 = [123.675, 116.28, 103.53]
    IMAGENET_STD_UINT8 = [58.395, 57.12, 57.375]
    CHECKPOINT_STATE_KEYS = ("model_state_dict", "state_dict")
    LIGHTNING_PREFIX = "model."
