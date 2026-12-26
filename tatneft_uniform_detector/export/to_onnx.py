"""Export an EfficientNet-B0 PyTorch checkpoint to ONNX format."""

import inspect
from pathlib import Path

import fire
import numpy as np
import onnx
import onnxruntime as ort
import torch

from tatneft_uniform_detector.constants import ClassificationConstants
from tatneft_uniform_detector.export.constants import OnnxConstants
from tatneft_uniform_detector.models.efficientnet import load_efficientnet_b0_checkpoint


def _verify_onnx_model(
    model: torch.nn.Module,
    onnx_path: Path,
    dummy_input: torch.Tensor,
) -> None:
    """Validate ONNX graph and check numerical parity against PyTorch."""
    onnx.checker.check_model(str(onnx_path))
    print(f"ONNX graph check passed: {onnx_path}")

    with torch.inference_mode():
        torch_output = model(dummy_input).cpu().numpy()

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    onnx_output = session.run(
        [OnnxConstants.OUTPUT_NAME.value],
        {OnnxConstants.INPUT_NAME.value: dummy_input.cpu().numpy()},
    )[0]

    max_abs_diff = float(np.max(np.abs(torch_output - onnx_output)))
    if not np.allclose(
        torch_output,
        onnx_output,
        rtol=OnnxConstants.VERIFY_RTOL.value,
        atol=OnnxConstants.VERIFY_ATOL.value,
    ):
        raise RuntimeError(
            f"ONNX numerical check failed for {onnx_path}: "
            f"max_abs_diff={max_abs_diff:.6e}"
        )
    print(
        f"ONNX numerical parity passed (PyTorch vs ONNX Runtime): "
        f"max_abs_diff={max_abs_diff:.6e} "
        f"(atol={OnnxConstants.VERIFY_ATOL.value}, "
        f"rtol={OnnxConstants.VERIFY_RTOL.value})"
    )


def export_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    num_classes: int = ClassificationConstants.DEFAULT_NUM_CLASSES.value,
    image_size: int = ClassificationConstants.DEFAULT_IMAGE_SIZE.value,
    batch_size: int = OnnxConstants.DEFAULT_BATCH_SIZE.value,
    opset_version: int = OnnxConstants.DEFAULT_OPSET_VERSION.value,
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
            OnnxConstants.INPUT_NAME.value: {0: "batch_size"},
            OnnxConstants.OUTPUT_NAME.value: {0: "batch_size"},
        }

    export_kwargs: dict[str, object] = {
        "input_names": [OnnxConstants.INPUT_NAME.value],
        "output_names": [OnnxConstants.OUTPUT_NAME.value],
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
    print(
        f"Exported ONNX model to {target_path} "
        f"(opset={opset_version}, dynamic_batch={dynamic_batch})"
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
