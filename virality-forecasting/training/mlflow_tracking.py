"""
MLflow experiment tracking for virality forecasting.

Design Decisions:
- Centralized experiment tracking
- Automatic metric and artifact logging
- Model versioning and registry support
- Integration with CI/CD pipelines
"""

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)

try:
    import mlflow
    from mlflow.tracking import MlflowClient
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


@dataclass
class ExperimentInfo:
    """Information about an MLflow experiment."""
    experiment_id: str
    name: str
    artifact_location: str
    lifecycle_stage: str
    tags: Dict[str, str]


@dataclass
class RunInfo:
    """Information about an MLflow run."""
    run_id: str
    experiment_id: str
    status: str
    start_time: datetime
    end_time: Optional[datetime]
    metrics: Dict[str, float]
    params: Dict[str, str]
    tags: Dict[str, str]


class MLflowTracker:
    """
    Wrapper for MLflow experiment tracking.

    Provides:
    - Experiment and run management
    - Metric and parameter logging
    - Artifact storage
    - Model registry integration
    """

    def __init__(
        self,
        tracking_uri: Optional[str] = None,
        experiment_name: str = "virality-forecasting",
        artifact_location: Optional[str] = None,
    ):
        """
        Initialize MLflow tracker.

        Args:
            tracking_uri: MLflow tracking server URI
            experiment_name: Name of the experiment
            artifact_location: Location for storing artifacts
        """
        if not HAS_MLFLOW:
            logger.warning("MLflow not installed. Tracking will be disabled.")
            self._enabled = False
            return

        self._enabled = True
        self._tracking_uri = tracking_uri or os.getenv(
            "MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"
        )
        self._experiment_name = experiment_name
        self._artifact_location = artifact_location

        # Initialize MLflow
        mlflow.set_tracking_uri(self._tracking_uri)
        self._client = MlflowClient()

        # Get or create experiment
        self._experiment = self._get_or_create_experiment()
        self._active_run = None

    def _get_or_create_experiment(self) -> Optional[ExperimentInfo]:
        """Get existing experiment or create new one."""
        if not self._enabled:
            return None

        experiment = mlflow.get_experiment_by_name(self._experiment_name)

        if experiment is None:
            experiment_id = mlflow.create_experiment(
                self._experiment_name,
                artifact_location=self._artifact_location,
            )
            experiment = mlflow.get_experiment(experiment_id)
            logger.info(f"Created experiment: {self._experiment_name}")
        else:
            logger.info(f"Using existing experiment: {self._experiment_name}")

        return ExperimentInfo(
            experiment_id=experiment.experiment_id,
            name=experiment.name,
            artifact_location=experiment.artifact_location or "",
            lifecycle_stage=experiment.lifecycle_stage,
            tags=experiment.tags,
        )

    def start_run(
        self,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        nested: bool = False,
    ) -> Optional[str]:
        """
        Start a new MLflow run.

        Args:
            run_name: Name for the run
            tags: Tags to attach to run
            nested: Whether this is a nested run

        Returns:
            Run ID
        """
        if not self._enabled:
            return None

        run_name = run_name or f"run_{datetime.now():%Y%m%d_%H%M%S}"

        self._active_run = mlflow.start_run(
            experiment_id=self._experiment.experiment_id if self._experiment else None,
            run_name=run_name,
            nested=nested,
        )

        if tags:
            mlflow.set_tags(tags)

        logger.info(f"Started MLflow run: {run_name} ({self._active_run.info.run_id})")
        return self._active_run.info.run_id

    def end_run(self, status: str = "FINISHED") -> None:
        """End the current run."""
        if not self._enabled or self._active_run is None:
            return

        mlflow.end_run(status=status)
        logger.info(f"Ended MLflow run: {self._active_run.info.run_id}")
        self._active_run = None

    @contextmanager
    def run(
        self,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ):
        """Context manager for MLflow runs."""
        run_id = self.start_run(run_name, tags)
        try:
            yield run_id
        except Exception as e:
            self.end_run(status="FAILED")
            raise
        else:
            self.end_run(status="FINISHED")

    def log_params(self, params: Dict[str, Any]) -> None:
        """Log parameters."""
        if not self._enabled:
            return

        # Convert all values to strings and handle nested dicts
        flat_params = self._flatten_dict(params)

        # MLflow has a limit on param value length
        truncated = {
            k: str(v)[:250] for k, v in flat_params.items()
        }

        mlflow.log_params(truncated)

    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None,
    ) -> None:
        """Log metrics."""
        if not self._enabled:
            return

        # Filter out non-numeric values
        numeric_metrics = {
            k: float(v) for k, v in metrics.items()
            if isinstance(v, (int, float)) and not (
                isinstance(v, float) and (v != v or abs(v) == float("inf"))
            )
        }

        mlflow.log_metrics(numeric_metrics, step=step)

    def log_metric(
        self,
        key: str,
        value: float,
        step: Optional[int] = None,
    ) -> None:
        """Log a single metric."""
        if not self._enabled:
            return

        mlflow.log_metric(key, value, step=step)

    def log_artifact(
        self,
        local_path: str,
        artifact_path: Optional[str] = None,
    ) -> None:
        """Log an artifact file."""
        if not self._enabled:
            return

        try:
            mlflow.log_artifact(local_path, artifact_path)
            logger.debug(f"Logged artifact: {local_path}")
        except Exception as e:
            # Artifact logging can fail with SQLite backend without server
            # Just log a warning and continue - the model is still saved locally
            logger.warning(f"Could not log artifact to MLflow (file still saved locally): {e}")

    def log_artifacts(
        self,
        local_dir: str,
        artifact_path: Optional[str] = None,
    ) -> None:
        """Log all files in a directory as artifacts."""
        if not self._enabled:
            return

        try:
            mlflow.log_artifacts(local_dir, artifact_path)
            logger.debug(f"Logged artifacts from: {local_dir}")
        except Exception as e:
            # Artifact logging can fail with SQLite backend without server
            logger.warning(f"Could not log artifacts to MLflow (files still saved locally): {e}")

    def log_model(
        self,
        model: Any,
        artifact_path: str = "model",
        registered_model_name: Optional[str] = None,
    ) -> None:
        """
        Log a model to MLflow.

        Args:
            model: Model to log
            artifact_path: Path within run artifacts
            registered_model_name: If provided, register model to registry
        """
        if not self._enabled:
            return

        # Detect model type and use appropriate logging
        model_type = type(model).__name__

        if "LightGBM" in model_type or hasattr(model, "booster_"):
            import mlflow.lightgbm
            mlflow.lightgbm.log_model(
                model,
                artifact_path,
                registered_model_name=registered_model_name,
            )
        elif hasattr(model, "state_dict"):
            # PyTorch model
            import mlflow.pytorch
            mlflow.pytorch.log_model(
                model,
                artifact_path,
                registered_model_name=registered_model_name,
            )
        else:
            # Generic sklearn-style model
            import mlflow.sklearn
            mlflow.sklearn.log_model(
                model,
                artifact_path,
                registered_model_name=registered_model_name,
            )

        logger.info(f"Logged model: {artifact_path}")

    def log_figure(
        self,
        figure: Any,
        artifact_file: str,
    ) -> None:
        """Log a matplotlib figure."""
        if not self._enabled:
            return

        mlflow.log_figure(figure, artifact_file)

    def set_tag(self, key: str, value: str) -> None:
        """Set a tag on the current run."""
        if not self._enabled:
            return

        mlflow.set_tag(key, value)

    def set_tags(self, tags: Dict[str, str]) -> None:
        """Set multiple tags on the current run."""
        if not self._enabled:
            return

        mlflow.set_tags(tags)

    def get_run(self, run_id: str) -> Optional[RunInfo]:
        """Get information about a run."""
        if not self._enabled:
            return None

        run = self._client.get_run(run_id)

        return RunInfo(
            run_id=run.info.run_id,
            experiment_id=run.info.experiment_id,
            status=run.info.status,
            start_time=datetime.fromtimestamp(run.info.start_time / 1000),
            end_time=datetime.fromtimestamp(run.info.end_time / 1000) if run.info.end_time else None,
            metrics=run.data.metrics,
            params=run.data.params,
            tags=run.data.tags,
        )

    def search_runs(
        self,
        filter_string: str = "",
        max_results: int = 100,
        order_by: Optional[List[str]] = None,
    ) -> List[RunInfo]:
        """Search for runs matching criteria."""
        if not self._enabled:
            return []

        runs = self._client.search_runs(
            experiment_ids=[self._experiment.experiment_id] if self._experiment else [],
            filter_string=filter_string,
            max_results=max_results,
            order_by=order_by or ["start_time DESC"],
        )

        return [
            RunInfo(
                run_id=r.info.run_id,
                experiment_id=r.info.experiment_id,
                status=r.info.status,
                start_time=datetime.fromtimestamp(r.info.start_time / 1000),
                end_time=datetime.fromtimestamp(r.info.end_time / 1000) if r.info.end_time else None,
                metrics=r.data.metrics,
                params=r.data.params,
                tags=r.data.tags,
            )
            for r in runs
        ]

    def get_best_run(
        self,
        metric: str,
        ascending: bool = True,
    ) -> Optional[RunInfo]:
        """Get the best run by a metric."""
        if not self._enabled:
            return None

        order = "ASC" if ascending else "DESC"
        runs = self.search_runs(
            filter_string=f"metrics.{metric} > 0",
            max_results=1,
            order_by=[f"metrics.{metric} {order}"],
        )

        return runs[0] if runs else None

    def _flatten_dict(
        self,
        d: Dict[str, Any],
        parent_key: str = "",
        sep: str = ".",
    ) -> Dict[str, Any]:
        """Flatten nested dictionary."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

    @property
    def is_enabled(self) -> bool:
        """Check if tracking is enabled."""
        return self._enabled

    @property
    def experiment_id(self) -> Optional[str]:
        """Get current experiment ID."""
        return self._experiment.experiment_id if self._experiment else None

    @property
    def run_id(self) -> Optional[str]:
        """Get current run ID."""
        return self._active_run.info.run_id if self._active_run else None
