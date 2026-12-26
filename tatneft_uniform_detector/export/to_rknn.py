"""Convert an ONNX EfficientNet-B0 model to FP16 RKNN format for RK3588."""

from pathlib import Path

import fire
import numpy as np
import onnxruntime as ort
from PIL import Image

from tatneft_uniform_detector.constants import (
    ClassificationConstants,
    InferenceConstants,
)
from tatneft_uniform_detector.data.constants import DataConstants, DownloadConstants
from tatneft_uniform_detector.export.constants import OnnxConstants, RknnConstants
from tatneft_uniform_detector.models.constants import EfficientNetConstants


def _check_rknn_status(return_code: int, step_name: str) -> None:
    """Raise an error if an RKNN Toolkit2 call returns a non-zero status."""
    if return_code != 0:
        raise RuntimeError(
            f"RKNN step '{step_name}' failed with return code {return_code}."
        )


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid for numpy arrays."""
    clipped = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _find_default_validation_images(max_per_class: int = 10) -> list[Path]:
    """Collect a balanced subset of validation images from local data/val."""
    val_dir = DownloadConstants.DEFAULT_OUTPUT_DIR.value / "val"
    if not val_dir.is_dir():
        return []

    image_paths: list[Path] = []
    class_dirs = [path for path in sorted(val_dir.iterdir()) if path.is_dir()]
    if class_dirs:
        for class_dir in class_dirs:
            class_images = [
                path
                for path in sorted(class_dir.rglob("*"))
                if path.is_file()
                and path.suffix.lower() in DataConstants.IMAGE_EXTENSIONS.value
            ]
            image_paths.extend(class_images[:max_per_class])
        return image_paths

    return [
        path
        for path in sorted(val_dir.rglob("*"))
        if path.is_file()
        and path.suffix.lower() in DataConstants.IMAGE_EXTENSIONS.value
    ][: max_per_class * 2]


def _load_rgb_image(image_path: Path, image_size: int) -> np.ndarray:
    """Load and resize an image to an HWC uint8 RGB array."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Validation image not found: {image_path}")
    with Image.open(image_path) as image:
        resized = image.convert("RGB").resize((image_size, image_size))
        return np.asarray(resized, dtype=np.uint8)


def _prepare_validation_batches(
    image_size: int,
    batch_size: int,
    validation_image: str | Path | None,
) -> list[np.ndarray]:
    """Build uint8 NHWC RGB batches for post-export RKNN validation."""
    if validation_image is not None:
        single_image = _load_rgb_image(Path(validation_image), image_size)
        return [np.repeat(single_image[np.newaxis, ...], batch_size, axis=0)]

    image_paths = _find_default_validation_images()
    if image_paths:
        images = [_load_rgb_image(path, image_size) for path in image_paths]
        batches: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            if len(chunk) < batch_size:
                if batches:
                    break
                chunk = chunk + [chunk[-1]] * (batch_size - len(chunk))
            batches.append(np.stack(chunk, axis=0))
        return batches

    rng = np.random.default_rng(RknnConstants.VERIFY_SEED.value)
    return [
        rng.integers(
            0,
            256,
            size=(batch_size, image_size, image_size, 3),
            dtype=np.uint8,
        )
    ]


def _normalize_for_onnx(sample_nhwc: np.ndarray) -> np.ndarray:
    """Apply ImageNet normalization and convert NHWC uint8 to NCHW float32."""
    mean = np.asarray(
        EfficientNetConstants.IMAGENET_MEAN_UINT8.value, dtype=np.float32
    ).reshape(1, 1, 1, 3)
    std = np.asarray(
        EfficientNetConstants.IMAGENET_STD_UINT8.value, dtype=np.float32
    ).reshape(1, 1, 1, 3)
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
    threshold: float = InferenceConstants.DEFAULT_THRESHOLD.value,
) -> dict[str, float]:
    """Validate an exported FP16 RKNN model against ONNX Runtime."""
    if not rknn_path.is_file() or rknn_path.stat().st_size == 0:
        raise RuntimeError(f"Exported RKNN file is missing or empty: {rknn_path}")

    status = rknn.init_runtime()
    _check_rknn_status(status, "init_runtime")

    batches = _prepare_validation_batches(
        image_size=image_size,
        batch_size=batch_size,
        validation_image=validation_image,
    )

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    onnx_input_name = session.get_inputs()[0].name

    onnx_outputs: list[np.ndarray] = []
    rknn_outputs: list[np.ndarray] = []
    for sample_nhwc in batches:
        onnx_input = _normalize_for_onnx(sample_nhwc)
        onnx_batch = np.asarray(
            session.run(None, {onnx_input_name: onnx_input})[0],
            dtype=np.float32,
        )
        rknn_batch = np.asarray(
            rknn.inference(inputs=[sample_nhwc], data_format="nhwc")[0],
            dtype=np.float32,
        )
        if onnx_batch.shape != rknn_batch.shape:
            raise RuntimeError(
                f"RKNN output shape mismatch: expected {onnx_batch.shape}, "
                f"got {rknn_batch.shape}."
            )
        onnx_outputs.append(onnx_batch)
        rknn_outputs.append(rknn_batch)

    onnx_output = np.concatenate(onnx_outputs, axis=0)
    rknn_output = np.concatenate(rknn_outputs, axis=0)

    abs_diff = np.abs(onnx_output - rknn_output)
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    onnx_preds = _sigmoid(onnx_output) >= threshold
    rknn_preds = _sigmoid(rknn_output) >= threshold
    agreement = float(np.mean(onnx_preds == rknn_preds))

    if not np.allclose(onnx_output, rknn_output, rtol=rtol, atol=atol):
        raise RuntimeError(
            f"RKNN FP16 validation failed for {rknn_path}: "
            f"max_abs_diff={max_abs_diff:.6e}, "
            f"mean_abs_diff={mean_abs_diff:.6e}, "
            f"agreement@{threshold}={agreement:.4f} "
            f"(rtol={rtol}, atol={atol})."
        )

    return {
        "num_samples": float(onnx_output.shape[0]),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "agreement": agreement,
        "threshold": threshold,
    }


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
            mean_values=[EfficientNetConstants.IMAGENET_MEAN_UINT8.value],
            std_values=[EfficientNetConstants.IMAGENET_STD_UINT8.value],
            target_platform=RknnConstants.TARGET_PLATFORM.value,
            float_dtype=RknnConstants.FLOAT_DTYPE.value,
            optimization_level=optimization_level,
        )
        _check_rknn_status(status, "config")

        status = rknn.load_onnx(
            model=str(source_path),
            inputs=[OnnxConstants.INPUT_NAME.value],
            input_size_list=[[batch_size, 3, image_size, image_size]],
        )
        _check_rknn_status(status, "load_onnx")

        status = rknn.build(do_quantization=False)
        _check_rknn_status(status, "build")

        status = rknn.export_rknn(str(target_path))
        _check_rknn_status(status, "export_rknn")

        if verify:
            metrics = _validate_rknn_model(
                rknn=rknn,
                onnx_path=source_path,
                rknn_path=target_path,
                image_size=image_size,
                batch_size=batch_size,
                validation_image=validation_image,
                atol=verify_atol,
                rtol=verify_rtol,
            )
            print(
                f"RKNN FP16 validation passed (n={int(metrics['num_samples'])}): "
                f"max_abs_diff={metrics['max_abs_diff']:.6e}, "
                f"mean_abs_diff={metrics['mean_abs_diff']:.6e}, "
                f"agreement@{metrics['threshold']}="
                f"{metrics['agreement']:.4f} ({metrics['agreement'] * 100:.2f}%)"
            )
    finally:
        rknn.release()

    return target_path


def main() -> None:
    """CLI entry point for FP16 RKNN export."""
    fire.Fire(export_to_rknn)


if __name__ == "__main__":
    main()
