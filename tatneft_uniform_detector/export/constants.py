from enum import Enum


class OnnxConstants(Enum):
    DEFAULT_OPSET_VERSION = 14
    DEFAULT_BATCH_SIZE = 1
    INPUT_NAME = "input"
    OUTPUT_NAME = "logits"
    VERIFY_ATOL = 1e-4
    VERIFY_RTOL = 1e-3


class RknnConstants(Enum):
    TARGET_PLATFORM = "rk3588"
    FLOAT_DTYPE = "float16"
    DEFAULT_BATCH_SIZE = 1
    DEFAULT_OPTIMIZATION_LEVEL = 3
    VERIFY_SEED = 42
    VERIFY_ATOL = 1e-2
    VERIFY_RTOL = 1e-2


class TensorrtConstants(Enum):
    DEFAULT_WORKSPACE_MB = 1024
    DEFAULT_MIN_BATCH = 1
    DEFAULT_OPT_BATCH = 8
    DEFAULT_MAX_BATCH = 32
    DEFAULT_IMAGE_SIZE = 224
    BYTES_PER_MB = 1024 * 1024
