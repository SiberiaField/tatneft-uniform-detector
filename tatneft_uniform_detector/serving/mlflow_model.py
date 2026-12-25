"""MLflow PyFunc wrapper around the exported ONNX uniform classifier."""

import base64
import io
from pathlib import Path

import fire
import mlflow.pyfunc
import pandas as pd
from PIL import Image

from tatneft_uniform_detector.constants import (
    InferenceConstants,
    ClassificationConstants
)
from tatneft_uniform_detector.infer import UniformOnnxPredictor


class UniformOnnxPyfuncModel(mlflow.pyfunc.PythonModel):
    """MLflow PyFunc model accepting ``image_base64`` or ``image_path``."""

    def __init__(
        self,
        image_size: int = ClassificationConstants.DEFAULT_IMAGE_SIZE.value,
        threshold: float = InferenceConstants.DEFAULT_THRESHOLD.value,
    ) -> None:
        self.image_size = image_size
        self.threshold = threshold
        self.predictor: UniformOnnxPredictor | None = None

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        """Load the ONNX artifact into ONNX Runtime."""
        model_path = context.artifacts["onnx_model"]
        self.predictor = UniformOnnxPredictor(
            model_path=model_path,
            image_size=self.image_size,
            threshold=self.threshold,
            use_cuda=False,
        )

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, object] | None = None,
    ) -> pd.DataFrame:
        """Run uniform classification on a DataFrame of images."""
        del context, params
        if self.predictor is None:
            raise RuntimeError("Predictor is not initialized.")

        images: list[Image.Image] = []
        if "image_base64" in model_input.columns:
            for encoded in model_input["image_base64"]:
                raw_bytes = base64.b64decode(encoded)
                with Image.open(io.BytesIO(raw_bytes)) as image_file:
                    images.append(image_file.convert("RGB"))
        elif "image_path" in model_input.columns:
            for raw_path in model_input["image_path"]:
                with Image.open(Path(str(raw_path))) as image_file:
                    images.append(image_file.convert("RGB"))
        else:
            raise ValueError(
                "Input DataFrame must contain an 'image_base64' "
                "or 'image_path' column."
            )

        return pd.DataFrame(self.predictor.predict_images(images))


def package_mlflow_model(
    onnx_path: str | Path,
    output_dir: str | Path,
    threshold: float = InferenceConstants.DEFAULT_THRESHOLD.value,
    image_size: int = ClassificationConstants.DEFAULT_IMAGE_SIZE.value,
) -> Path:
    """Save an ONNX model as an MLflow PyFunc package for MLflow Serving."""
    source_path = Path(onnx_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {source_path}")

    target_dir = Path(output_dir)
    if target_dir.exists():
        import shutil

        shutil.rmtree(target_dir)

    pyfunc_model = UniformOnnxPyfuncModel(
        image_size=image_size,
        threshold=threshold,
    )
    mlflow.pyfunc.save_model(
        path=str(target_dir),
        python_model=pyfunc_model,
        artifacts={"onnx_model": str(source_path)},
        pip_requirements=[
            "mlflow",
            "numpy",
            "onnxruntime",
            "pandas",
            "pillow",
        ],
    )
    print(f"Saved MLflow serving model to {target_dir}")
    return target_dir


def main() -> None:
    """CLI entry point for packaging an MLflow serving model."""
    fire.Fire(package_mlflow_model)


if __name__ == "__main__":
    main()
