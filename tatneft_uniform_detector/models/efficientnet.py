"""EfficientNet-B0 model builder and checkpoint loader."""

import pickle
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from tatneft_uniform_detector.constants import ClassificationConstants
from tatneft_uniform_detector.models.constants import EfficientNetConstants


def build_efficientnet_b0(
    num_classes: int = ClassificationConstants.DEFAULT_NUM_CLASSES.value,
    pretrained: bool = False,
) -> nn.Module:
    """Create a standard EfficientNet-B0 classifier.

    Args:
        num_classes: Number of output logits (1 for binary classification).
        pretrained: Whether to initialize backbone weights from ImageNet-1K.

    Returns:
        Configured EfficientNet-B0 ``nn.Module``.
    """
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(
        in_features=in_features,
        out_features=num_classes,
    )
    return model


def _extract_state_dict(checkpoint: dict) -> dict[str, torch.Tensor]:
    """Extract a model state dictionary from a loaded checkpoint mapping."""
    state_dict = checkpoint
    for key in EfficientNetConstants.CHECKPOINT_STATE_KEYS.value:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            state_dict = checkpoint[key]
            break

    if not state_dict:
        raise ValueError("Checkpoint state dictionary is empty.")

    if all(
        key.startswith(EfficientNetConstants.LIGHTNING_PREFIX.value)
        for key in state_dict
    ):
        prefix_len = len(EfficientNetConstants.LIGHTNING_PREFIX.value)
        state_dict = {key[prefix_len:]: value for key, value in state_dict.items()}

    return state_dict


def load_efficientnet_b0_checkpoint(
    checkpoint_path: str | Path,
    num_classes: int = ClassificationConstants.DEFAULT_NUM_CLASSES.value,
    device: str = "cpu",
) -> nn.Module:
    """Load an EfficientNet-B0 model from a ``.pt`` checkpoint.

    Supports raw ``state_dict``, training checkpoint dicts containing
    ``"model_state_dict"`` or ``"state_dict"`` (including PyTorch Lightning
    checkpoints with a ``"model."`` prefix), and pickled ``nn.Module`` files.

    Args:
        checkpoint_path: Path to the ``.pt`` file.
        num_classes: Number of output logits used when reconstructing from a
            state dictionary.
        device: Target device for the loaded model.

    Returns:
        Model in evaluation mode placed on ``device``.
    """
    source_path = Path(checkpoint_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {source_path}")

    try:
        loaded = torch.load(source_path, map_location=device, weights_only=True)
    except pickle.UnpicklingError:
        loaded = torch.load(
            source_path,
            map_location=device,
            weights_only=False,
        )
        if not isinstance(loaded, nn.Module):
            raise TypeError(
                f"Expected pickled nn.Module in {source_path}, "
                f"got {type(loaded).__name__}."
            )
        return loaded.to(device).eval()

    if isinstance(loaded, nn.Module):
        return loaded.to(device).eval()

    if not isinstance(loaded, dict):
        raise TypeError(
            f"Unsupported checkpoint format in {source_path}: "
            f"{type(loaded).__name__}."
        )

    state_dict = _extract_state_dict(loaded)
    model = build_efficientnet_b0(num_classes=num_classes, pretrained=False)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()
