"""Export an EfficientNet-B0 PyTorch checkpoint to ONNX format."""

import inspect
from pathlib import Path

import fire
import numpy as np
import onnx
import onnxruntime as ort
import torch

from tatneft_uniform_detector.models.efficientnet import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_NUM_CLASSES,
    load_efficientnet_b0_checkpoint,
)

DEFAULT_OPSET_VERSION = 14
DEFAULT_BATCH_SIZE = 1
INPUT_NAME = "input"
OUTPUT_NAME = "logits"
VERIFY_ATOL = 1e-4
VERIFY_RTOL = 1e-3


def _verify_onnx_model(
    model: torch.nn.Module,
    onnx_path: Path,
    dummy_input: torch.Tensor,
) -> None:
    """Validate ONNX graph and check numerical parity against PyTorch."""
    onnx.checker.check_model(str(onnx_path))

    with torch.inference_mode():
        torch_output = model(dummy_input).cpu().numpy()

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    onnx_output = session.run(
        [OUTPUT_NAME],
        {INPUT_NAME: dummy_input.cpu().numpy()},
    )[0]

    max_abs_diff = float(np.max(np.abs(torch_output - onnx_output)))
    if not np.allclose(
        torch_output,
        onnx_output,
        rtol=VERIFY_RTOL,
        atol=VERIFY_ATOL,
    ):
        raise RuntimeError(
            f"ONNX numerical check failed for {onnx_path}: "
            f"max_abs_diff={max_abs_diff:.6e}"
        )


def export_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    num_classes: int = DEFAULT_NUM_CLASSES,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    opset_version: int = DEFAULT_OPSET_VERSION,
    dynamic_batch: bool = True,
    verify: bool = True,
) -> Path:
    """Export an EfficientNet-B0 ``.pt`` checkpoint to ONNX.

    Args:
        checkpoint_path: Path to the input PyTorch ``.pt`` checkpoint.
        output_path: Destination path for the ``.onnx`` model.
        num_classes: Number of output logits of the classifier head.
        image_size: Spatial input size (height and width).
        batch_size: Dummy batch size used during tracing.
        opset_version: Target ONNX opset version.
        dynamic_batch: Whether to mark the batch dimension as dynamic.
        verify: Whether to run ``onnx.checker`` and ONNX Runtime parity check.

    Returns:
        Path to the exported ONNX file.
    """
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_efficientnet_b0_checkpoint(
        checkpoint_path=checkpoint_path,
        num_classes=num_classes,
        device="cpu",
    )
    dummy_input = torch.randn(
        batch_size,
        3,
        image_size,
        image_size,
        dtype=torch.float32,
    )

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            INPUT_NAME: {0: "batch_size"},
            OUTPUT_NAME: {0: "batch_size"},
        }

    export_kwargs: dict[str, object] = {
        "input_names": [INPUT_NAME],
        "output_names": [OUTPUT_NAME],
        "opset_version": opset_version,
        "do_constant_folding": True,
        "dynamic_axes": dynamic_axes,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        model,
        dummy_input,
        str(target_path),
        **export_kwargs,
    )

    if verify:
        _verify_onnx_model(
            model=model,
            onnx_path=target_path,
            dummy_input=dummy_input,
        )

    return target_path


def main() -> None:
    """CLI entry point for ONNX export."""
    fire.Fire(export_to_onnx)


if __name__ == "__main__":
    main()
