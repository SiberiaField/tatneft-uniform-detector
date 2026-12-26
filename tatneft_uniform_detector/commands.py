"""Unified Fire + Hydra CLI entrypoint for tatneft-uniform-detector."""

from pathlib import Path

import fire

from tatneft_uniform_detector.config_utils import load_config


class Commands:
    """Project command suite configured via Hydra overrides."""

    def download_data(self, *overrides: str) -> Path:
        """Download or pull dataset via DVC / Hugging Face Hub."""
        from tatneft_uniform_detector.data.download import ensure_data

        cfg = load_config(list(overrides))
        return ensure_data(
            data_dir=cfg.data.data_dir,
            repo_id=str(cfg.data.repo_id),
            revision=cfg.data.revision,
            use_dvc=bool(cfg.data.use_dvc),
        )

    def train(self, *overrides: str) -> Path:
        """Train EfficientNet-B0 binary uniform classifier."""
        from tatneft_uniform_detector.train import train as run_train

        cfg = load_config(list(overrides))
        return run_train(cfg=cfg)

    def infer(self, *overrides: str) -> list[dict[str, object]]:
        """Run standalone ONNX inference on an image or directory."""
        from tatneft_uniform_detector.infer import infer as run_infer

        cfg = load_config(list(overrides))
        return run_infer(
            model_path=cfg.infer.model_path,
            input_path=cfg.infer.input_path,
            output_path=cfg.infer.output_path,
            image_size=int(cfg.infer.image_size),
            threshold=float(cfg.infer.threshold),
            batch_size=int(cfg.infer.batch_size),
            use_cuda=bool(cfg.infer.use_cuda),
            data_dir=cfg.data.data_dir,
            repo_id=str(cfg.data.repo_id),
            revision=cfg.data.revision,
            use_dvc=bool(cfg.data.use_dvc),
        )

    def export_onnx(self, *overrides: str) -> Path:
        """Export the trained PyTorch checkpoint to ONNX."""
        from tatneft_uniform_detector.export.to_onnx import export_to_onnx

        cfg = load_config(list(overrides))
        return export_to_onnx(
            checkpoint_path=cfg.export.checkpoint_path,
            output_path=cfg.export.onnx_path,
            num_classes=int(cfg.model.num_classes),
            image_size=int(cfg.export.image_size),
            batch_size=int(cfg.export.batch_size),
            opset_version=int(cfg.export.opset_version),
            dynamic_batch=bool(cfg.export.dynamic_batch),
            verify=bool(cfg.export.verify),
        )

    def export_tensorrt(self, *overrides: str) -> Path:
        """Convert the ONNX model to a TensorRT engine."""
        from tatneft_uniform_detector.export.to_tensorrt import (
            export_to_tensorrt,
        )

        cfg = load_config(list(overrides))
        return export_to_tensorrt(
            onnx_path=cfg.export.onnx_path,
            output_path=cfg.export.tensorrt_path,
            fp16=bool(cfg.export.trt_fp16),
            workspace_mb=int(cfg.export.trt_workspace_mb),
            min_batch=int(cfg.export.trt_min_batch),
            opt_batch=int(cfg.export.trt_opt_batch),
            max_batch=int(cfg.export.trt_max_batch),
            image_size=int(cfg.export.image_size),
        )

    def export_rknn(self, *overrides: str) -> Path:
        """Convert the ONNX model to FP16 RKNN format for RK3588."""
        from tatneft_uniform_detector.export.to_rknn import export_to_rknn

        cfg = load_config(list(overrides))
        return export_to_rknn(
            onnx_path=cfg.export.onnx_path,
            output_path=cfg.export.rknn_path,
            image_size=int(cfg.export.image_size),
            batch_size=int(cfg.export.rknn_batch_size),
            optimization_level=int(cfg.export.rknn_optimization_level),
            verify=bool(cfg.export.verify),
            verify_atol=float(cfg.export.rknn_verify_atol),
            verify_rtol=float(cfg.export.rknn_verify_rtol),
        )

    def prepare_serving(self, *overrides: str) -> Path:
        """Package the ONNX model for MLflow Serving."""
        from tatneft_uniform_detector.serving.mlflow_model import (
            package_mlflow_model,
        )

        cfg = load_config(list(overrides))
        return package_mlflow_model(
            onnx_path=cfg.export.onnx_path,
            output_dir=cfg.export.mlflow_model_dir,
            threshold=float(cfg.infer.threshold),
            image_size=int(cfg.infer.image_size),
        )


def main() -> None:
    """CLI entry point exposing project commands."""
    fire.Fire(Commands)


if __name__ == "__main__":
    main()
