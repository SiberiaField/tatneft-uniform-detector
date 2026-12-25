"""Convert an ONNX EfficientNet-B0 model to FP16 RKNN format for RK3588."""

from pathlib import Path

import fire
import numpy as np
import onnxruntime as ort
from PIL import Image

from tatneft_uniform_detector.constants import ClassificationConstants
from tatneft_uniform_detector.models.constants import EfficientNetConstanst
from tatneft_uniform_detector.export.constants import RknnConstants


def _check_rknn_status(return_code: int, step_name: str) -> None:
    """Raise an error if an RKNN Toolkit2 call returns a non-zero status."""
    if return_code != 0:
        raise RuntimeError(
            f"RKNN step '{step_name}' failed with return code {return_code}."
        )


def _prepare_validation_input(
    image_size: int,
    batch_size: int,
    validation_image: str | Path | None,
) -> np.ndarray:
    """Build a uint8 NHWC RGB batch for post-export RKNN validation."""
    if validation_image is not None:
        image_path = Path(validation_image)
        if not image_path.is_file():
            raise FileNotFoundError(f"Validation image not found: {image_path}")
        with Image.open(image_path) as image:
            resized = image.convert("RGB").resize((image_size, image_size))
            single_image = np.asarray(resized, dtype=np.uint8)
        return np.repeat(single_image[np.newaxis, ...], batch_size, axis=0)

    rng = np.random.default_rng(RknnConstants.VERIFY_SEED.value)
    return rng.integers(
        0,
        256,
        size=(batch_size, image_size, image_size, 3),
        dtype=np.uint8,
    )


def _normalize_for_onnx(sample_nhwc: np.ndarray) -> np.ndarray:
    """Apply ImageNet normalization and convert NHWC uint8 to NCHW float32."""
    mean = np.asarray(EfficientNetConstanst.IMAGENET_MEAN_UINT8.value, dtype=np.float32).reshape(1, 1, 1, 3)
    std = np.asarray(EfficientNetConstanst.IMAGENET_STD_UINT8.value, dtype=np.float32).reshape(1, 1, 1, 3)
    normalized = (sample_nhwc.astype(np.float32) - mean) / std
    return np.ascontiguousarray(np.transpose(normalized, (0, 3, 1, 2)))


def _validate_rknn_model(
    rknn: object,
    onnx_path: Path,
    rknn_path: Path,
    image_size: int,
    batch_size: int,
    validation_image: str | Path | None,
    atol: float,
    rtol: float,
) -> float:
    """Validate an exported FP16 RKNN model against ONNX Runtime."""
    if not rknn_path.is_file() or rknn_path.stat().st_size == 0:
        raise RuntimeError(f"Exported RKNN file is missing or empty: {rknn_path}")

    status = rknn.init_runtime()
    _check_rknn_status(status, "init_runtime")

    sample_nhwc = _prepare_validation_input(
        image_size=image_size,
        batch_size=batch_size,
        validation_image=validation_image,
    )
    onnx_input = _normalize_for_onnx(sample_nhwc)

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    onnx_input_name = session.get_inputs()[0].name
    onnx_output = np.asarray(
        session.run(None, {onnx_input_name: onnx_input})[0],
        dtype=np.float32,
    )
    rknn_output = np.asarray(
        rknn.inference(inputs=[sample_nhwc], data_format="nhwc")[0],
        dtype=np.float32,
    )

    if onnx_output.shape != rknn_output.shape:
        raise RuntimeError(
            f"RKNN output shape mismatch: expected {onnx_output.shape}, "
            f"got {rknn_output.shape}."
        )

    max_abs_diff = float(np.max(np.abs(onnx_output - rknn_output)))
    if not np.allclose(onnx_output, rknn_output, rtol=rtol, atol=atol):
        raise RuntimeError(
            f"RKNN FP16 validation failed for {rknn_path}: "
            f"max_abs_diff={max_abs_diff:.6e} (rtol={rtol}, atol={atol})."
        )

    return max_abs_diff


def export_to_rknn(
    onnx_path: str | Path,
    output_path: str | Path,
    image_size: int = ClassificationConstants.DEFAULT_IMAGE_SIZE.value,
    batch_size: int = RknnConstants.DEFAULT_BATCH_SIZE.value,
    optimization_level: int = RknnConstants.DEFAULT_OPTIMIZATION_LEVEL.value,
    verify: bool = True,
    validation_image: str | Path | None = None,
    verify_atol: float = RknnConstants.VERIFY_ATOL.value,
    verify_rtol: float = RknnConstants.VERIFY_RTOL.value,
    verbose: bool = False,
) -> Path:
    """Convert an ONNX model to FP16 RKNN format targeting RK3588.

    Args:
        onnx_path: Path to the source ``.onnx`` model.
        output_path: Destination path for the exported ``.rknn`` file.
        image_size: Spatial input size (height and width).
        batch_size: Fixed batch size for the RKNN input tensor.
        optimization_level: RKNN graph optimization level (0-3).
        verify: Validate the exported RKNN model in the simulator against
            ONNX Runtime after export.
        validation_image: Optional path to a sample image used for validation.
            When omitted, a deterministic synthetic RGB batch is used.
        verify_atol: Absolute tolerance for FP16 validation.
        verify_rtol: Relative tolerance for FP16 validation.
        verbose: Enable verbose RKNN Toolkit2 logging.

    Returns:
        Path to the exported RKNN file.
    """
    try:
        from rknn.api import RKNN
    except ImportError as exc:
        raise ImportError(
            "rknn-toolkit2 is not installed. Install it with "
            "`uv sync --extra rknn` (supported on x86_64 Linux)."
        ) from exc

    source_path = Path(onnx_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {source_path}")

    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    rknn = RKNN(verbose=verbose)
    try:
        status = rknn.config(
            mean_values=[EfficientNetConstanst.IMAGENET_MEAN_UINT8.value],
            std_values=[EfficientNetConstanst.IMAGENET_STD_UINT8.value],
            target_platform=RknnConstants.TARGET_PLATFORM.value,
            float_dtype=RknnConstants.FLOAT_DTYPE.value,
            optimization_level=optimization_level,
        )
        _check_rknn_status(status, "config")

        status = rknn.load_onnx(
            model=str(source_path),
            input_size_list=[[batch_size, 3, image_size, image_size]],
        )
        _check_rknn_status(status, "load_onnx")

        status = rknn.build(do_quantization=False)
        _check_rknn_status(status, "build")

        status = rknn.export_rknn(str(target_path))
        _check_rknn_status(status, "export_rknn")

        if verify:
            max_abs_diff = _validate_rknn_model(
                rknn=rknn,
                onnx_path=source_path,
                rknn_path=target_path,
                image_size=image_size,
                batch_size=batch_size,
                validation_image=validation_image,
                atol=verify_atol,
                rtol=verify_rtol,
            )
            print(f"RKNN FP16 validation passed: " f"max_abs_diff={max_abs_diff:.6e}")
    finally:
        rknn.release()

    return target_path


def main() -> None:
    """CLI entry point for FP16 RKNN export."""
    fire.Fire(export_to_rknn)


if __name__ == "__main__":
    main()
