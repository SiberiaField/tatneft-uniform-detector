"""Lightweight ONNX inference module with minimal dependencies."""

import csv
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
from tatneft_uniform_detector.data.download import ensure_data


def preprocess_image(
    image: Image.Image,
    image_size: int = ClassificationConstants.DEFAULT_IMAGE_SIZE.value,
) -> np.ndarray:
    """Resize and normalize a PIL image to NCHW-ready CHW float32 array."""
    resized = image.convert("RGB").resize(
        (image_size, image_size),
        resample=Image.Resampling.BILINEAR,
    )
    array = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.asarray(InferenceConstants.IMAGENET_MEAN.value, dtype=np.float32)
    std = np.asarray(InferenceConstants.IMAGENET_STD.value, dtype=np.float32)
    normalized = (array - mean) / std
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1)))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid for numpy arrays."""
    clipped = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _collect_image_paths(input_path: Path) -> list[Path]:
    """Resolve a single image path or recursively collect images in a dir."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        paths = sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file()
            and path.suffix.lower() in DataConstants.IMAGE_EXTENSIONS.value
        )
        if not paths:
            raise ValueError(
                f"No images found in {input_path} "
                f"with extensions {DataConstants.IMAGE_EXTENSIONS.value}."
            )
        return paths
    raise FileNotFoundError(f"Input path not found: {input_path}")


class UniformOnnxPredictor:
    """ONNX Runtime predictor for binary uniform classification."""

    def __init__(
        self,
        model_path: str | Path,
        image_size: int = ClassificationConstants.DEFAULT_IMAGE_SIZE.value,
        threshold: float = InferenceConstants.DEFAULT_THRESHOLD.value,
        use_cuda: bool = False,
    ) -> None:
        source_path = Path(model_path)
        if not source_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {source_path}")

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_cuda
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(
            str(source_path),
            providers=providers,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.image_size = image_size
        self.threshold = threshold

    def _run_batch(self, batch: np.ndarray) -> np.ndarray:
        """Run ONNX Runtime inference on a float32 NCHW batch."""
        logits = self.session.run(
            [self.output_name],
            {self.input_name: batch},
        )[0]
        return _sigmoid(np.asarray(logits, dtype=np.float32).reshape(-1))

    def predict_images(
        self,
        images: list[Image.Image],
    ) -> list[dict[str, object]]:
        """Predict uniform probabilities and labels for in-memory PIL images."""
        if not images:
            return []
        batch = np.stack(
            [preprocess_image(image, self.image_size) for image in images],
            axis=0,
        )
        probs = self._run_batch(batch)
        results: list[dict[str, object]] = []
        for prob in probs:
            prob_float = float(prob)
            label = int(prob_float >= self.threshold)
            results.append(
                {
                    "uniform_prob": prob_float,
                    "predicted_label": label,
                    "predicted_class": ClassificationConstants.CLASS_NAMES.value[label],
                }
            )
        return results

    def predict_paths(
        self,
        image_paths: list[Path],
        batch_size: int = InferenceConstants.DEFAULT_BATCH_SIZE.value,
    ) -> list[dict[str, object]]:
        """Run batched inference over a list of image paths."""
        results: list[dict[str, object]] = []
        for start_idx in range(0, len(image_paths), batch_size):
            chunk_paths = image_paths[start_idx : start_idx + batch_size]
            images: list[Image.Image] = []
            for path in chunk_paths:
                with Image.open(path) as image_file:
                    images.append(image_file.convert("RGB"))
            chunk_preds = self.predict_images(images)
            for path, pred in zip(chunk_paths, chunk_preds):
                results.append({"image_path": str(path), **pred})
        return results


def infer(
    model_path: str | Path = "artifacts/efficientnet_b0_uniform.onnx",
    input_path: str | Path = "data/val/in_uniform",
    output_path: str | Path = "artifacts/predictions.csv",
    image_size: int = ClassificationConstants.DEFAULT_IMAGE_SIZE.value,
    threshold: float = InferenceConstants.DEFAULT_THRESHOLD.value,
    batch_size: int = InferenceConstants.DEFAULT_BATCH_SIZE.value,
    use_cuda: bool = False,
    data_dir: str | Path | None = None,
    repo_id: str | None = None,
    revision: str | None = None,
    use_dvc: bool = True,
) -> list[dict[str, object]]:
    """Run ONNX inference on an image or directory and save CSV results."""
    target_input = Path(input_path)
    if not target_input.exists() and data_dir is not None:
        ensure_data(
            data_dir=data_dir,
            repo_id=repo_id or DownloadConstants.DEFAULT_REPO_ID.value,
            revision=revision or DownloadConstants.DEFAULT_REVISION.value,
            use_dvc=use_dvc,
        )

    image_paths = _collect_image_paths(target_input)
    predictor = UniformOnnxPredictor(
        model_path=model_path,
        image_size=image_size,
        threshold=threshold,
        use_cuda=use_cuda,
    )
    results = predictor.predict_paths(
        image_paths=image_paths,
        batch_size=batch_size,
    )

    csv_path = Path(output_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_path",
        "uniform_prob",
        "predicted_label",
        "predicted_class",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved {len(results)} predictions to {csv_path}")
    return results


def main() -> None:
    """CLI entry point for standalone ONNX inference."""
    fire.Fire(infer)


if __name__ == "__main__":
    main()
