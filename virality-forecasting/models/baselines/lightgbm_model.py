"""
LightGBM baseline model for virality prediction.

Design Decisions:
- Uses gradient boosting for tabular features
- Supports both regression and classification objectives
- Provides feature importance analysis
- Efficient training with early stopping
"""

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

logger = logging.getLogger(__name__)


@dataclass
class LightGBMConfig:
    """Configuration for LightGBM model."""
    # Core parameters
    objective: str = "regression"  # regression, binary, poisson
    metric: str = "rmse"
    num_leaves: int = 31
    learning_rate: float = 0.05
    n_estimators: int = 500

    # Regularization
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 5
    min_child_samples: int = 20
    reg_alpha: float = 0.1
    reg_lambda: float = 0.1

    # Training
    early_stopping_rounds: int = 50
    verbose: int = -1
    n_jobs: int = -1
    random_state: int = 42

    # Custom
    monotone_constraints: Optional[dict[str, int]] = None

    def to_params(self) -> dict:
        """Convert to LightGBM parameter dict."""
        params = {
            "objective": self.objective,
            "metric": self.metric,
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "n_estimators": self.n_estimators,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "min_child_samples": self.min_child_samples,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "verbose": self.verbose,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
        }
        return params


@dataclass
class FeatureImportance:
    """Container for feature importance results."""
    feature_names: list[str]
    gain_importance: np.ndarray
    split_importance: np.ndarray

    def top_features(self, n: int = 20, by: str = "gain") -> list[tuple[str, float]]:
        """Get top N most important features."""
        importance = self.gain_importance if by == "gain" else self.split_importance
        indices = np.argsort(importance)[::-1][:n]
        return [(self.feature_names[i], float(importance[i])) for i in indices]

    def to_dict(self) -> dict[str, float]:
        """Convert to feature name -> importance dict."""
        return {
            name: float(imp)
            for name, imp in zip(self.feature_names, self.gain_importance)
        }


class LightGBMViralityModel:
    """
    LightGBM-based virality prediction model.

    Serves as a strong baseline and provides interpretable
    feature importance.
    """

    def __init__(self, config: Optional[LightGBMConfig] = None):
        if not HAS_LIGHTGBM:
            raise ImportError("lightgbm required. Install with: pip install lightgbm")

        self.config = config or LightGBMConfig()
        self.model: Optional[lgb.LGBMRegressor] = None
        self.feature_names: list[str] = []
        self._is_fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        feature_names: Optional[list[str]] = None,
        sample_weights: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """
        Train the model.

        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training targets (n_samples,)
            X_val: Validation features
            y_val: Validation targets
            feature_names: Names of features
            sample_weights: Optional sample weights

        Returns:
            Dict with training metrics and info
        """
        self.feature_names = feature_names or [f"f_{i}" for i in range(X_train.shape[1])]

        # Create model
        if self.config.objective == "regression":
            self.model = lgb.LGBMRegressor(**self.config.to_params())
        else:
            self.model = lgb.LGBMClassifier(**self.config.to_params())

        # Prepare callbacks
        callbacks = []
        if self.config.early_stopping_rounds and X_val is not None:
            callbacks.append(lgb.early_stopping(self.config.early_stopping_rounds))
            callbacks.append(lgb.log_evaluation(period=100))

        # Prepare evaluation set
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]

        # Train
        fit_params = {
            "X": X_train,
            "y": y_train,
            "sample_weight": sample_weights,
            "feature_name": self.feature_names,
            "callbacks": callbacks,
        }

        if eval_set:
            fit_params["eval_set"] = eval_set

        self.model.fit(**fit_params)
        self._is_fitted = True

        # Collect training info
        training_info = {
            "n_estimators": self.model.n_estimators_,
            "best_iteration": getattr(self.model, "best_iteration_", self.model.n_estimators_),
            "feature_importance": self.get_feature_importance().to_dict(),
        }

        if hasattr(self.model, "best_score_"):
            training_info["best_score"] = self.model.best_score_

        logger.info(
            f"Training complete: {training_info['best_iteration']} iterations, "
            f"n_features={len(self.feature_names)}"
        )

        return training_info

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generate predictions.

        Args:
            X: Features (n_samples, n_features)

        Returns:
            Predictions (n_samples,)
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Generate probability predictions (for classification).

        Args:
            X: Features (n_samples, n_features)

        Returns:
            Probabilities (n_samples, n_classes)
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        else:
            raise ValueError("predict_proba only available for classification models")

    def get_feature_importance(self) -> FeatureImportance:
        """Get feature importance scores."""
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        gain_importance = self.model.feature_importances_
        split_importance = self.model.booster_.feature_importance(importance_type="split")

        return FeatureImportance(
            feature_names=self.feature_names,
            gain_importance=gain_importance,
            split_importance=split_importance,
        )

    def save(self, path: Union[str, Path]) -> None:
        """Save model to disk."""
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "config": self.config,
            "model": self.model,
            "feature_names": self.feature_names,
        }

        with open(path, "wb") as f:
            pickle.dump(state, f)

        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "LightGBMViralityModel":
        """Load model from disk."""
        with open(path, "rb") as f:
            state = pickle.load(f)

        model = cls(config=state["config"])
        model.model = state["model"]
        model.feature_names = state["feature_names"]
        model._is_fitted = True

        logger.info(f"Model loaded from {path}")
        return model

    def cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_folds: int = 5,
        feature_names: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """
        Perform cross-validation.

        Returns:
            Dict with CV scores and statistics
        """
        from sklearn.model_selection import KFold

        self.feature_names = feature_names or [f"f_{i}" for i in range(X.shape[1])]

        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=self.config.random_state)

        train_scores = []
        val_scores = []
        feature_importances = []

        for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Create fresh model for each fold
            if self.config.objective == "regression":
                fold_model = lgb.LGBMRegressor(**self.config.to_params())
            else:
                fold_model = lgb.LGBMClassifier(**self.config.to_params())

            callbacks = [
                lgb.early_stopping(self.config.early_stopping_rounds),
            ]

            fold_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                feature_name=self.feature_names,
                callbacks=callbacks,
            )

            # Score
            train_pred = fold_model.predict(X_train)
            val_pred = fold_model.predict(X_val)

            train_rmse = np.sqrt(np.mean((train_pred - y_train) ** 2))
            val_rmse = np.sqrt(np.mean((val_pred - y_val) ** 2))

            train_scores.append(train_rmse)
            val_scores.append(val_rmse)
            feature_importances.append(fold_model.feature_importances_)

            logger.info(f"Fold {fold + 1}: train_rmse={train_rmse:.4f}, val_rmse={val_rmse:.4f}")

        # Aggregate results
        avg_importance = np.mean(feature_importances, axis=0)

        results = {
            "train_scores": train_scores,
            "val_scores": val_scores,
            "train_mean": np.mean(train_scores),
            "train_std": np.std(train_scores),
            "val_mean": np.mean(val_scores),
            "val_std": np.std(val_scores),
            "feature_importance": FeatureImportance(
                feature_names=self.feature_names,
                gain_importance=avg_importance,
                split_importance=avg_importance,  # Approximation
            ).to_dict(),
        }

        return results
