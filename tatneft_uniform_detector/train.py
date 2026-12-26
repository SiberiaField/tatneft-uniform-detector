"""Train EfficientNet-B0 binary uniform classifier with PyTorch Lightning."""

import os
import subprocess
from pathlib import Path

import fire
import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn as nn
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from tatneft_uniform_detector.config_utils import load_config
from tatneft_uniform_detector.constants import ClassificationConstants, TrainConstants
from tatneft_uniform_detector.data.datamodule import UniformDataModule
from tatneft_uniform_detector.metrics import (
    compute_classification_metrics,
    plot_classification_metrics,
    plot_training_curves,
)
from tatneft_uniform_detector.models.efficientnet import build_efficientnet_b0


def get_git_commit_id() -> str:
    """Return the current git commit SHA, or ``'unknown'`` on failure."""
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class UniformClassifierModule(pl.LightningModule):
    """LightningModule for EfficientNet-B0 binary uniform classification."""

    def __init__(
        self,
        pos_weight: float = 1.0,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        epochs: int = 40,
        warmup_epochs: int = 5,
        warmup_start_factor: float = 0.1,
        scheduler_min_lr: float = 1e-6,
        mixup_alpha: float = 0.1,
        frozen_layers: int = 2,
        feature_dropout_prob: float = 0.2,
        decision_threshold: float = 0.5,
        n_bootstraps: int = 1000,
        seed: int = 67,
        num_classes: int = 1,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.model = build_efficientnet_b0(
            num_classes=num_classes,
            pretrained=pretrained,
        )
        for layer in self.model.features[:frozen_layers]:
            for param in layer.parameters():
                param.requires_grad = False

        self.feature_dropout = nn.Dropout2d(p=feature_dropout_prob)
        self.frozen_layers = frozen_layers
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], dtype=torch.float32)
        )
        self._val_outputs: dict[int, list[dict[str, object]]] = {
            0: [],
            1: [],
        }
        self.history: dict[str, list[float]] = {}

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Run EfficientNet-B0 with optional train-time Dropout2d."""
        features = self.model.features[: self.frozen_layers](images)
        features = self.feature_dropout(features)
        features = self.model.features[self.frozen_layers :](features)
        pooled = self.model.avgpool(features)
        flattened = torch.flatten(pooled, 1)
        return self.model.classifier(flattened)

    def _apply_mixup(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Beta-distributed mixup to a training batch."""
        alpha = self.hparams.mixup_alpha
        if alpha <= 0.0:
            return images, targets
        mixup_weight = float(np.random.beta(alpha, alpha))
        permutation = torch.randperm(images.size(0), device=images.device)
        mixed_images = (
            mixup_weight * images + (1.0 - mixup_weight) * images[permutation]
        )
        mixed_targets = (
            mixup_weight * targets + (1.0 - mixup_weight) * targets[permutation]
        )
        return mixed_images, mixed_targets

    def _record_history(self, name: str, value: float) -> None:
        """Append a scalar metric value to the in-memory epoch history."""
        self.history.setdefault(name, []).append(float(value))

    def on_train_epoch_start(self) -> None:
        """Log the current optimizer learning rate at epoch start."""
        optimizer = self.optimizers()
        if isinstance(optimizer, list):
            optimizer = optimizer[0]
        if optimizer is not None and optimizer.param_groups:
            current_lr = float(optimizer.param_groups[0]["lr"])
            self.log(
                "train/lr",
                current_lr,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
            )
        self.log(
            "step",
            float(self.current_epoch + 1),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )

    def training_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        """Perform a single training step with mixup and weighted BCE loss."""
        del batch_idx
        images, class_ids = batch
        targets = class_ids.float()
        images, targets = self._apply_mixup(images, targets)

        logits = self(images).squeeze(1)
        loss = self.criterion(logits, targets)
        self.log(
            "train/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    def on_train_epoch_end(self) -> None:
        """Record epoch-averaged training loss for curve plotting."""
        if self.trainer.sanity_checking:
            return
        train_loss = self.trainer.callback_metrics.get("train/loss")
        if train_loss is not None:
            self._record_history("train/loss", float(train_loss.item()))

    def validation_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Collect validation loss, labels, and probabilities per split."""
        del batch_idx
        images, class_ids = batch
        targets = class_ids.float()

        logits = self(images).squeeze(1)
        loss = self.criterion(logits, targets)
        probs = torch.sigmoid(logits)

        self._val_outputs.setdefault(dataloader_idx, []).append(
            {
                "loss": float(loss.detach().item()),
                "labels": targets.detach().cpu().numpy().astype(int),
                "probs": probs.detach().cpu().numpy(),
            }
        )

    def on_validation_epoch_end(self) -> None:
        """Aggregate grayscale and color validation metrics and log them."""
        if self.trainer.sanity_checking:
            self._val_outputs = {0: [], 1: []}
            return

        split_losses: dict[str, float] = {}
        metrics_to_log: dict[str, float] = {}

        for dataloader_idx, split_name in enumerate(TrainConstants.VAL_SPLITS.value):
            outputs = self._val_outputs.get(dataloader_idx, [])
            if not outputs:
                continue

            split_loss = float(np.mean([item["loss"] for item in outputs]))
            labels = np.concatenate([item["labels"] for item in outputs])
            probs = np.concatenate([item["probs"] for item in outputs])

            split_losses[split_name] = split_loss
            metrics_to_log[f"validation/{split_name}/loss"] = split_loss
            self._record_history(f"validation/{split_name}/loss", split_loss)

            split_metrics = compute_classification_metrics(
                labels=labels,
                probs=probs,
                threshold=self.hparams.decision_threshold,
                with_ci=(split_name == "grayscale"),
                n_bootstraps=self.hparams.n_bootstraps,
                random_state=self.hparams.seed,
                class_names=ClassificationConstants.CLASS_NAMES.value,
            )
            for metric_name, metric_value in split_metrics.items():
                full_name = f"validation/{split_name}/{metric_name}"
                metrics_to_log[full_name] = metric_value
                if metric_name in ("f1_macro", "roc_auc"):
                    self._record_history(full_name, metric_value)

        if split_losses:
            combined_loss = float(np.mean(list(split_losses.values())))
            metrics_to_log["validation/combined_loss"] = combined_loss
            self._record_history("validation/combined_loss", combined_loss)

        if metrics_to_log:
            metrics_to_log["step"] = float(self.current_epoch + 1)
            self.log_dict(metrics_to_log, prog_bar=False, sync_dist=False)

        self._val_outputs = {0: [], 1: []}

    def configure_optimizers(self) -> dict[str, object]:
        """Configure AdamW with linear warmup followed by cosine decay."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        warmup_epochs = min(self.hparams.warmup_epochs, self.hparams.epochs)
        cosine_epochs = max(1, self.hparams.epochs - warmup_epochs)

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=self.hparams.warmup_start_factor,
            total_iters=max(1, warmup_epochs),
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_epochs,
            eta_min=self.hparams.scheduler_min_lr,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[max(1, warmup_epochs)],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }


def _evaluate_loader(
    module: UniformClassifierModule,
    loader: DataLoader,
    device: torch.device,
    decision_threshold: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Run final evaluation of the best checkpoint on a single DataLoader."""
    module.eval()
    module.to(device)
    criterion = module.criterion.to(device)

    total_loss = 0.0
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.inference_mode():
        for images, class_ids in loader:
            images = images.to(device)
            targets = class_ids.to(device, dtype=torch.float32)

            logits = module(images).squeeze(1)
            total_loss += float(criterion(logits, targets).item())
            probs = torch.sigmoid(logits).cpu().numpy()

            all_labels.append(targets.cpu().numpy().astype(int))
            all_probs.append(probs)

    labels = np.concatenate(all_labels)
    probs = np.concatenate(all_probs)
    preds = (probs >= decision_threshold).astype(int)
    avg_loss = total_loss / max(1, len(loader))
    return avg_loss, labels, probs, preds


def _log_figure_to_mlflow(
    mlflow_logger: MLFlowLogger,
    figure,
    artifact_path: str,
) -> None:
    """Log a matplotlib Figure to MLflow when a run ID is active."""
    if mlflow_logger.run_id is not None:
        mlflow_logger.experiment.log_figure(
            mlflow_logger.run_id,
            figure,
            artifact_path,
        )


def _save_final_artifacts(
    best_module: UniformClassifierModule,
    val_loaders: list[DataLoader],
    history: dict[str, list[float]],
    mlflow_logger: MLFlowLogger,
    plots_dir: Path,
    decision_threshold: float,
) -> None:
    """Evaluate best checkpoint, save plots to ``plots_dir``, log to MLflow."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_metrics: dict[str, float] = {}
    split_losses: list[float] = []

    for split_name, loader in zip(TrainConstants.VAL_SPLITS.value, val_loaders):
        loss, labels, probs, preds = _evaluate_loader(
            best_module,
            loader,
            device,
            decision_threshold=decision_threshold,
        )
        split_losses.append(loss)
        split_metrics = compute_classification_metrics(
            labels=labels,
            probs=probs,
            threshold=decision_threshold,
            with_ci=False,
            class_names=ClassificationConstants.CLASS_NAMES.value,
        )
        best_metrics[f"best_validation/{split_name}/loss"] = loss
        for metric_name, metric_value in split_metrics.items():
            best_metrics[f"best_validation/{split_name}/{metric_name}"] = metric_value

        figure = plot_classification_metrics(
            labels=labels,
            preds=preds,
            probs=probs,
            class_names=ClassificationConstants.CLASS_NAMES.value,
            title_prefix=f"Best checkpoint — {split_name}",
        )
        plot_path = plots_dir / f"validation_{split_name}_metrics.png"
        figure.savefig(plot_path, dpi=150)
        _log_figure_to_mlflow(
            mlflow_logger,
            figure,
            f"validation_{split_name}/classification_metrics.png",
        )

    if split_losses:
        best_metrics["best_validation/combined_loss"] = float(np.mean(split_losses))

    if mlflow_logger.run_id is not None and best_metrics:
        mlflow_logger.log_metrics(best_metrics)

    curves_figure = plot_training_curves(history)
    curves_path = plots_dir / "training_curves.png"
    curves_figure.savefig(curves_path, dpi=150)
    _log_figure_to_mlflow(mlflow_logger, curves_figure, "training_curves.png")


def train(
    cfg: DictConfig | None = None,
    datamodule: pl.LightningDataModule | None = None,
) -> Path:
    """Train EfficientNet-B0 using Hydra config and save a standard ``.pt``.

    Args:
        cfg: Composed Hydra ``DictConfig``. Loaded from ``configs/`` when None.
        datamodule: Optional pre-constructed ``LightningDataModule``.

    Returns:
        Path to the saved standard EfficientNet-B0 ``.pt`` checkpoint.
    """
    if cfg is None:
        cfg = load_config()

    seed = int(cfg.seed)
    pl.seed_everything(seed, workers=True)
    commit_id = get_git_commit_id()

    if datamodule is None:
        datamodule = UniformDataModule(
            data_dir=cfg.data.data_dir,
            batch_size=int(cfg.data.batch_size),
            image_size=int(cfg.data.image_size),
            num_workers=int(cfg.data.num_workers),
            seed=seed,
            grayscale_prob=float(cfg.data.grayscale_prob),
            repo_id=str(cfg.data.repo_id),
            revision=cfg.data.revision,
            use_dvc=bool(cfg.data.use_dvc),
        )

    datamodule.prepare_data()
    datamodule.setup("fit")
    pos_weight = float(getattr(datamodule, "pos_weight", 1.0))

    decision_threshold = float(cfg.train.decision_threshold)
    checkpoint_dir = Path(cfg.train.checkpoint_dir)
    best_model_path = Path(cfg.train.best_model_path)
    plots_dir = Path(cfg.train.plots_dir)

    hparams = {
        "epochs": int(cfg.train.epochs),
        "learning_rate": float(cfg.train.learning_rate),
        "scheduler": "cosine_with_warmup",
        "warmup_epochs": int(cfg.train.warmup_epochs),
        "warmup_start_factor": float(cfg.train.warmup_start_factor),
        "scheduler_min_lr": float(cfg.train.scheduler_min_lr),
        "weight_decay": float(cfg.train.weight_decay),
        "batch_size": int(cfg.data.batch_size),
        "image_size": int(cfg.data.image_size),
        "mixup_alpha": float(cfg.train.mixup_alpha),
        "frozen_layers": int(cfg.model.frozen_layers),
        "feature_dropout_prob": float(cfg.model.feature_dropout_prob),
        "grayscale_augmentation_probability": float(cfg.data.grayscale_prob),
        "n_bootstraps": int(cfg.train.n_bootstraps),
        "decision_threshold": decision_threshold,
        "checkpoint_metric": "validation/combined_loss",
        "pos_weight": pos_weight,
        "seed": seed,
        "train_samples": int(getattr(datamodule, "num_train_samples", 0)),
        "val_samples": int(getattr(datamodule, "num_val_samples", 0)),
        "git_commit_id": commit_id,
    }

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        str(cfg.logging.tracking_uri),
    )
    mlflow_logger = MLFlowLogger(
        experiment_name=str(cfg.logging.experiment_name),
        run_name=str(cfg.logging.run_name),
        tracking_uri=tracking_uri,
    )
    mlflow_logger.log_hyperparams(hparams)

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best",
        monitor="validation/combined_loss",
        mode="min",
        save_top_k=1,
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    module = UniformClassifierModule(
        pos_weight=pos_weight,
        learning_rate=float(cfg.train.learning_rate),
        weight_decay=float(cfg.train.weight_decay),
        epochs=int(cfg.train.epochs),
        warmup_epochs=int(cfg.train.warmup_epochs),
        warmup_start_factor=float(cfg.train.warmup_start_factor),
        scheduler_min_lr=float(cfg.train.scheduler_min_lr),
        mixup_alpha=float(cfg.train.mixup_alpha),
        frozen_layers=int(cfg.model.frozen_layers),
        feature_dropout_prob=float(cfg.model.feature_dropout_prob),
        decision_threshold=decision_threshold,
        n_bootstraps=int(cfg.train.n_bootstraps),
        seed=seed,
        num_classes=int(cfg.model.num_classes),
        pretrained=bool(cfg.model.pretrained),
    )

    trainer = pl.Trainer(
        max_epochs=int(cfg.train.epochs),
        accelerator="auto",
        devices="auto",
        deterministic=True,
        logger=mlflow_logger,
        callbacks=[checkpoint_callback, lr_monitor],
        num_sanity_val_steps=0,
    )
    trainer.fit(module, datamodule=datamodule)

    best_ckpt_path = checkpoint_callback.best_model_path
    if best_ckpt_path:
        best_module = UniformClassifierModule.load_from_checkpoint(
            best_ckpt_path,
            pretrained=False,
        )
    else:
        best_module = module

    best_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_module.model.state_dict(),
            "params": hparams,
            "git_commit_id": commit_id,
        },
        best_model_path,
    )

    val_loaders = datamodule.val_dataloader()
    if isinstance(val_loaders, DataLoader):
        val_loaders = [val_loaders]
    _save_final_artifacts(
        best_module=best_module,
        val_loaders=val_loaders,
        history=module.history,
        mlflow_logger=mlflow_logger,
        plots_dir=plots_dir,
        decision_threshold=decision_threshold,
    )

    if mlflow_logger.run_id is not None:
        mlflow_logger.experiment.log_artifact(
            mlflow_logger.run_id,
            str(best_model_path),
            artifact_path="models",
        )

    return best_model_path


def _cli(*overrides: str) -> Path:
    """Run training with optional Hydra CLI overrides."""
    return train(cfg=load_config(list(overrides)))


def main() -> None:
    """CLI entry point for training."""
    fire.Fire(_cli)


if __name__ == "__main__":
    main()
