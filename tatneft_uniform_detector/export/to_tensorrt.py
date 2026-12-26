"""Convert an ONNX EfficientNet-B0 model into a TensorRT engine."""

from pathlib import Path

import fire

from tatneft_uniform_detector.export.constants import TensorrtConstants


def export_to_tensorrt(
    onnx_path: str | Path,
    output_path: str | Path,
    fp16: bool = True,
    workspace_mb: int = TensorrtConstants.DEFAULT_WORKSPACE_MB.value,
    min_batch: int = TensorrtConstants.DEFAULT_MIN_BATCH.value,
    opt_batch: int = TensorrtConstants.DEFAULT_OPT_BATCH.value,
    max_batch: int = TensorrtConstants.DEFAULT_MAX_BATCH.value,
    image_size: int = TensorrtConstants.DEFAULT_IMAGE_SIZE.value,
    verbose: bool = False,
) -> Path:
    """Build a serialized TensorRT engine from an ONNX model.

    Args:
        onnx_path: Path to the source ``.onnx`` model.
        output_path: Destination path for the serialized ``.engine`` file.
        fp16: Enable FP16 precision when supported by the target GPU.
        workspace_mb: Maximum TensorRT workspace memory pool size in MB.
        min_batch: Minimum batch size for dynamic-batch optimization profiles.
        opt_batch: Optimal batch size for dynamic-batch optimization profiles.
        max_batch: Maximum batch size for dynamic-batch optimization profiles.
        image_size: Spatial input size (height and width).
        verbose: Enable verbose TensorRT logging.

    Returns:
        Path to the saved TensorRT engine file.
    """
    try:
        import tensorrt as trt
    except ImportError as exc:
        raise ImportError(
            "TensorRT is not installed. Install it with "
            "`uv sync --extra tensorrt` on a compatible CUDA environment."
        ) from exc

    source_path = Path(onnx_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {source_path}")

    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    severity = trt.Logger.VERBOSE if verbose else trt.Logger.WARNING
    logger = trt.Logger(severity)
    builder = trt.Builder(logger)
    explicit_batch_flag = getattr(
        trt.NetworkDefinitionCreationFlag,
        "EXPLICIT_BATCH",
        None,
    )
    network_flags = (
        1 << int(explicit_batch_flag) if explicit_batch_flag is not None else 0
    )
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(source_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        joined_errors = "\n".join(errors)
        raise RuntimeError(
            f"Failed to parse ONNX model {source_path}:\n{joined_errors}"
        )

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE,
        workspace_mb * TensorrtConstants.BYTES_PER_MB.value,
    )

    fp16_flag = getattr(trt.BuilderFlag, "FP16", None)
    if fp16:
        if fp16_flag is not None and getattr(builder, "platform_has_fast_fp16", True):
            config.set_flag(fp16_flag)
        elif fp16_flag is None:
            print(
                f"BuilderFlag.FP16 is not available in TensorRT {trt.__version__}; "
                "building with default precision."
            )

    input_tensor = network.get_input(0)
    if input_tensor.shape[0] == -1:
        profile = builder.create_optimization_profile()
        min_shape = (min_batch, 3, image_size, image_size)
        opt_shape = (opt_batch, 3, image_size, image_size)
        max_shape = (max_batch, 3, image_size, image_size)
        profile.set_shape(input_tensor.name, min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError(
            f"TensorRT failed to build serialized engine for {source_path}."
        )

    target_path.write_bytes(bytes(serialized_engine))
    print(f"Exported TensorRT engine to {target_path}")
    return target_path


def main() -> None:
    """CLI entry point for TensorRT export."""
    fire.Fire(export_to_tensorrt)


if __name__ == "__main__":
    main()
