"""
Training pipeline for virality forecasting models.

Design Decisions:
- Unified pipeline for all model types
- Supports distributed training
- Integrated experiment tracking with MLflow
- Checkpoint management and early stopping
"""

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from training.mlflow_tracking import MLflowTracker
from training.validation import TemporalValidator, ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for training pipeline."""
    # Model
    model_type: str = "lightgbm"  # lightgbm, temporal_transformer, gnn

    # Data
    batch_size: int = 256
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    embargo_hours: float = 24.0  # Gap between train/val/test

    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    max_epochs: int = 100
    early_stopping_patience: int = 10
    gradient_clip_norm: float = 1.0

    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_frequency: int = 5  # Save every N epochs
    keep_best_n: int = 3

    # Experiment tracking
    experiment_name: str = "virality-forecasting"
    run_name: Optional[str] = None
    tags: Dict[str, str] = field(default_factory=dict)

    # Hardware
    device: str = "auto"  # auto, cpu, cuda
    num_workers: int = 4
    mixed_precision: bool = True


@dataclass
class TrainingState:
    """State of training progress."""
    epoch: int = 0
    global_step: int = 0
    best_val_metric: float = float("inf")
    best_epoch: int = 0
    early_stop_counter: int = 0

    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    val_metrics: List[Dict[str, float]] = field(default_factory=list)


class TrainingPipeline:
    """
    Unified training pipeline for all virality prediction models.

    Handles:
    - Data splitting with temporal awareness
    - Training loop with validation
    - Early stopping and checkpointing
    - Experiment tracking
    """

    def __init__(
        self,
        config: TrainingConfig,
        tracker: Optional[MLflowTracker] = None,
    ):
        self.config = config
        self.tracker = tracker or MLflowTracker(
            experiment_name=config.experiment_name,
        )

        self.state = TrainingState()
        self._device = self._setup_device()
        self._checkpoint_dir = Path(config.checkpoint_dir)
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _setup_device(self) -> str:
        """Determine device for training."""
        if self.config.device == "auto":
            if HAS_TORCH and torch.cuda.is_available():
                return "cuda"
            return "cpu"
        return self.config.device

    def train(
        self,
        model: Any,
        train_data: Tuple[np.ndarray, np.ndarray],
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Train a model.

        Args:
            model: Model to train
            train_data: Tuple of (features, targets)
            val_data: Optional validation data
            feature_names: Names of features

        Returns:
            Training results dict
        """
        X_train, y_train = train_data

        if val_data is None:
            # Split training data
            n_val = int(len(X_train) * self.config.val_ratio)
            X_val, y_val = X_train[-n_val:], y_train[-n_val:]
            X_train, y_train = X_train[:-n_val], y_train[:-n_val]
        else:
            X_val, y_val = val_data

        logger.info(f"Training with {len(X_train)} samples, validating with {len(X_val)}")

        # Start MLflow run
        run_name = self.config.run_name or f"train_{datetime.now():%Y%m%d_%H%M%S}"
        self.tracker.start_run(run_name)
        self.tracker.log_params(self.config.__dict__)

        try:
            if self.config.model_type == "lightgbm":
                result = self._train_lightgbm(
                    model, X_train, y_train, X_val, y_val, feature_names
                )
            else:
                result = self._train_pytorch(
                    model, X_train, y_train, X_val, y_val
                )

            # Log final metrics
            self.tracker.log_metrics(result)

            return result

        finally:
            self.tracker.end_run()

    def _train_lightgbm(
        self,
        model,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: Optional[List[str]],
    ) -> Dict[str, Any]:
        """Train LightGBM model."""
        training_info = model.fit(
            X_train, y_train,
            X_val=X_val, y_val=y_val,
            feature_names=feature_names,
        )

        # Evaluate on validation set
        val_pred = model.predict(X_val)
        val_rmse = np.sqrt(np.mean((val_pred - y_val) ** 2))
        val_mae = np.mean(np.abs(val_pred - y_val))

        result = {
            "val_rmse": val_rmse,
            "val_mae": val_mae,
            "n_estimators": training_info.get("n_estimators", 0),
            "best_iteration": training_info.get("best_iteration", 0),
        }

        # Save model
        model_path = self._checkpoint_dir / "best_model.pkl"
        model.save(model_path)
        self.tracker.log_artifact(str(model_path))

        return result

    def _train_pytorch(
        self,
        model: nn.Module,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Dict[str, Any]:
        """Train PyTorch model."""
        if not HAS_TORCH:
            raise ImportError("PyTorch required for training neural models")

        model = model.to(self._device)

        # Create data loaders
        train_dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        )
        val_dataset = TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.float32),
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True,
        )

        # Optimizer and scheduler
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.max_epochs,
        )

        # Loss function
        criterion = nn.MSELoss()

        # Mixed precision
        scaler = None
        if self.config.mixed_precision and self._device == "cuda":
            scaler = torch.cuda.amp.GradScaler()

        # Training loop
        for epoch in range(self.config.max_epochs):
            self.state.epoch = epoch

            # Train epoch
            train_loss = self._train_epoch(
                model, train_loader, optimizer, criterion, scaler
            )
            self.state.train_losses.append(train_loss)

            # Validate
            val_loss, val_metrics = self._validate(
                model, val_loader, criterion
            )
            self.state.val_losses.append(val_loss)
            self.state.val_metrics.append(val_metrics)

            # Update scheduler
            scheduler.step()

            # Log to MLflow
            self.tracker.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                **{f"val_{k}": v for k, v in val_metrics.items()},
                "learning_rate": optimizer.param_groups[0]["lr"],
            }, step=epoch)

            logger.info(
                f"Epoch {epoch + 1}/{self.config.max_epochs}: "
                f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}"
            )

            # Early stopping
            if val_loss < self.state.best_val_metric:
                self.state.best_val_metric = val_loss
                self.state.best_epoch = epoch
                self.state.early_stop_counter = 0

                # Save best model
                self._save_checkpoint(model, optimizer, "best_model.pt")
            else:
                self.state.early_stop_counter += 1
                if self.state.early_stop_counter >= self.config.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

            # Periodic checkpoint
            if (epoch + 1) % self.config.save_frequency == 0:
                self._save_checkpoint(model, optimizer, f"checkpoint_epoch_{epoch + 1}.pt")

        # Load best model
        self._load_checkpoint(model, "best_model.pt")

        return {
            "best_val_loss": self.state.best_val_metric,
            "best_epoch": self.state.best_epoch,
            "final_epoch": self.state.epoch,
            "train_losses": self.state.train_losses,
            "val_losses": self.state.val_losses,
        }

    def _train_epoch(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        scaler: Optional[Any],
    ) -> float:
        """Train for one epoch."""
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self._device)
            batch_y = batch_y.to(self._device)

            optimizer.zero_grad()

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    output = model(batch_x)
                    if isinstance(output, tuple):
                        output = output[0]
                    loss = criterion(output.squeeze(), batch_y)

                scaler.scale(loss).backward()

                if self.config.gradient_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        self.config.gradient_clip_norm,
                    )

                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(batch_x)
                if isinstance(output, tuple):
                    output = output[0]
                loss = criterion(output.squeeze(), batch_y)

                loss.backward()

                if self.config.gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        self.config.gradient_clip_norm,
                    )

                optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            self.state.global_step += 1

        return total_loss / num_batches

    def _validate(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        criterion: nn.Module,
    ) -> Tuple[float, Dict[str, float]]:
        """Validate model."""
        model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self._device)
                batch_y = batch_y.to(self._device)

                output = model(batch_x)
                if isinstance(output, tuple):
                    output = output[0]

                loss = criterion(output.squeeze(), batch_y)
                total_loss += loss.item()

                all_preds.append(output.squeeze().cpu().numpy())
                all_targets.append(batch_y.cpu().numpy())

        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)

        avg_loss = total_loss / len(val_loader)

        # Compute metrics
        metrics = {
            "rmse": np.sqrt(np.mean((all_preds - all_targets) ** 2)),
            "mae": np.mean(np.abs(all_preds - all_targets)),
            "r2": 1 - np.sum((all_preds - all_targets) ** 2) / (
                np.sum((all_targets - all_targets.mean()) ** 2) + 1e-8
            ),
        }

        return avg_loss, metrics

    def _save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        filename: str,
    ) -> None:
        """Save training checkpoint."""
        checkpoint_path = self._checkpoint_dir / filename

        torch.save({
            "epoch": self.state.epoch,
            "global_step": self.state.global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_metric": self.state.best_val_metric,
            "config": self.config.__dict__,
        }, checkpoint_path)

        logger.debug(f"Saved checkpoint: {checkpoint_path}")

    def _load_checkpoint(
        self,
        model: nn.Module,
        filename: str,
    ) -> None:
        """Load training checkpoint."""
        checkpoint_path = self._checkpoint_dir / filename

        if not checkpoint_path.exists():
            logger.warning(f"Checkpoint not found: {checkpoint_path}")
            return

        checkpoint = torch.load(checkpoint_path, map_location=self._device)
        model.load_state_dict(checkpoint["model_state_dict"])

        logger.info(f"Loaded checkpoint: {checkpoint_path}")


class TensorDataset(Dataset):
    """Simple tensor dataset."""

    def __init__(self, *tensors):
        self.tensors = tensors

    def __getitem__(self, index):
        return tuple(t[index] for t in self.tensors)

    def __len__(self):
        return len(self.tensors[0])


def main():
    """Entry point for training script."""
    import argparse

    parser = argparse.ArgumentParser(description="Train virality forecasting model")
    parser.add_argument("--model-type", default="lightgbm", choices=["lightgbm", "temporal_transformer", "gnn"])
    parser.add_argument("--data-path", required=True, help="Path to training data")
    parser.add_argument("--output-dir", default="./models", help="Output directory")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)

    args = parser.parse_args()

    config = TrainingConfig(
        model_type=args.model_type,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        checkpoint_dir=args.output_dir,
    )

    pipeline = TrainingPipeline(config)

    # Load data and train (implementation depends on data format)
    logger.info(f"Training {args.model_type} model")
    logger.info(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
