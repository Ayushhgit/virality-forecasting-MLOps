"""
Data leakage detection and prevention for virality prediction.

Design Decisions:
- Prevents future information from leaking into training
- Validates temporal ordering of features vs labels
- Detects common leakage patterns (target encoding, look-ahead)
- Provides automated auditing for feature pipelines
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LeakageReport:
    """Report from leakage analysis."""
    passed: bool
    issues: list[str]
    warnings: list[str]
    stats: dict

    def __str__(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        lines = [f"Leakage Check: {status}"]

        if self.issues:
            lines.append("\nCritical Issues:")
            for issue in self.issues:
                lines.append(f"  - {issue}")

        if self.warnings:
            lines.append("\nWarnings:")
            for warning in self.warnings:
                lines.append(f"  - {warning}")

        return "\n".join(lines)


class LeakageChecker:
    """
    Detects and prevents data leakage in ML pipelines.

    Leakage Types Detected:
    1. Temporal leakage: Using future data to predict past
    2. Target leakage: Features derived from the target
    3. Train-test contamination: Same content in train and test
    4. Feature-target correlation anomalies
    """

    def __init__(
        self,
        embargo_hours: float = 24.0,
        max_correlation: float = 0.95,
        min_unique_ratio: float = 0.01,
    ):
        """
        Initialize leakage checker.

        Args:
            embargo_hours: Minimum gap between train and test
            max_correlation: Maximum allowed feature-target correlation
            min_unique_ratio: Minimum ratio of unique values (detect constants)
        """
        self.embargo_hours = embargo_hours
        self.max_correlation = max_correlation
        self.min_unique_ratio = min_unique_ratio

    def check_temporal_leakage(
        self,
        feature_timestamps: list[datetime],
        label_timestamps: list[datetime],
        content_ids: list[str],
    ) -> LeakageReport:
        """
        Check for temporal leakage between features and labels.

        Features should be computed BEFORE labels are observed.

        Args:
            feature_timestamps: When each feature was computed
            label_timestamps: When each label was observed
            content_ids: Content identifiers for each sample

        Returns:
            LeakageReport with findings
        """
        issues = []
        warnings = []
        stats = {
            "total_samples": len(content_ids),
            "leaky_samples": 0,
            "future_features": 0,
        }

        if len(feature_timestamps) != len(label_timestamps):
            issues.append("Timestamp arrays have different lengths")
            return LeakageReport(passed=False, issues=issues, warnings=warnings, stats=stats)

        leaky_samples = []
        for i, (feat_time, label_time, cid) in enumerate(
            zip(feature_timestamps, label_timestamps, content_ids)
        ):
            if feat_time > label_time:
                leaky_samples.append(cid)
                stats["future_features"] += 1

        stats["leaky_samples"] = len(leaky_samples)

        if leaky_samples:
            issues.append(
                f"Found {len(leaky_samples)} samples with features computed AFTER labels. "
                f"Examples: {leaky_samples[:5]}"
            )

        # Check for suspiciously close timestamps
        close_samples = 0
        for feat_time, label_time in zip(feature_timestamps, label_timestamps):
            gap_hours = (label_time - feat_time).total_seconds() / 3600
            if 0 < gap_hours < 1:  # Less than 1 hour gap
                close_samples += 1

        if close_samples > len(content_ids) * 0.1:
            warnings.append(
                f"{close_samples} samples have < 1 hour between feature and label time"
            )

        passed = len(issues) == 0
        return LeakageReport(passed=passed, issues=issues, warnings=warnings, stats=stats)

    def check_train_test_split(
        self,
        train_ids: set[str],
        test_ids: set[str],
        train_timestamps: list[datetime],
        test_timestamps: list[datetime],
    ) -> LeakageReport:
        """
        Check for train-test contamination.

        Args:
            train_ids: Content IDs in training set
            test_ids: Content IDs in test set
            train_timestamps: Timestamps for training samples
            test_timestamps: Timestamps for test samples

        Returns:
            LeakageReport with findings
        """
        issues = []
        warnings = []
        stats = {
            "train_size": len(train_ids),
            "test_size": len(test_ids),
            "overlap_count": 0,
            "temporal_violation_count": 0,
        }

        # Check for ID overlap
        overlap = train_ids & test_ids
        stats["overlap_count"] = len(overlap)

        if overlap:
            issues.append(
                f"Found {len(overlap)} content IDs in BOTH train and test sets. "
                f"Examples: {list(overlap)[:5]}"
            )

        # Check temporal ordering
        if train_timestamps and test_timestamps:
            max_train = max(train_timestamps)
            min_test = min(test_timestamps)
            gap_hours = (min_test - max_train).total_seconds() / 3600

            if gap_hours < 0:
                issues.append(
                    f"Test set contains samples BEFORE training set "
                    f"(gap: {gap_hours:.1f} hours)"
                )
                stats["temporal_violation_count"] = sum(
                    1 for t in test_timestamps if t < max_train
                )

            elif gap_hours < self.embargo_hours:
                warnings.append(
                    f"Short embargo period: {gap_hours:.1f} hours "
                    f"(recommended: {self.embargo_hours})"
                )

        passed = len(issues) == 0
        return LeakageReport(passed=passed, issues=issues, warnings=warnings, stats=stats)

    def check_feature_target_correlation(
        self,
        features: np.ndarray,
        target: np.ndarray,
        feature_names: Optional[list[str]] = None,
    ) -> LeakageReport:
        """
        Check for suspiciously high feature-target correlations.

        High correlation might indicate target leakage.

        Args:
            features: Feature matrix (n_samples, n_features)
            target: Target array (n_samples,)
            feature_names: Optional names for features

        Returns:
            LeakageReport with findings
        """
        issues = []
        warnings = []
        stats = {
            "n_features": features.shape[1],
            "high_corr_features": 0,
            "constant_features": 0,
        }

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(features.shape[1])]

        high_corr_features = []
        constant_features = []

        for i in range(features.shape[1]):
            feat = features[:, i]
            name = feature_names[i]

            # Check for constant features
            unique_ratio = len(np.unique(feat)) / len(feat)
            if unique_ratio < self.min_unique_ratio:
                constant_features.append(name)
                continue

            # Check correlation with target
            if np.std(feat) > 1e-6 and np.std(target) > 1e-6:
                corr = np.corrcoef(feat, target)[0, 1]
                if abs(corr) > self.max_correlation:
                    high_corr_features.append((name, corr))

        stats["high_corr_features"] = len(high_corr_features)
        stats["constant_features"] = len(constant_features)

        if high_corr_features:
            issues.append(
                f"Found {len(high_corr_features)} features with suspiciously high "
                f"target correlation (>{self.max_correlation}): "
                f"{[(n, f'{c:.3f}') for n, c in high_corr_features[:5]]}"
            )

        if constant_features:
            warnings.append(
                f"Found {len(constant_features)} near-constant features: "
                f"{constant_features[:5]}"
            )

        passed = len(issues) == 0
        return LeakageReport(passed=passed, issues=issues, warnings=warnings, stats=stats)

    def check_target_encoding_leakage(
        self,
        encoded_features: np.ndarray,
        original_categories: np.ndarray,
        target: np.ndarray,
        is_train: np.ndarray,
    ) -> LeakageReport:
        """
        Check for target encoding leakage.

        Target encoding should only use training data, not test.

        Args:
            encoded_features: Target-encoded feature values
            original_categories: Original categorical values
            target: Target values
            is_train: Boolean mask for training samples

        Returns:
            LeakageReport with findings
        """
        issues = []
        warnings = []
        stats = {
            "train_samples": is_train.sum(),
            "test_samples": (~is_train).sum(),
            "categories_checked": 0,
            "leaky_categories": 0,
        }

        # Group by category
        unique_cats = np.unique(original_categories)
        stats["categories_checked"] = len(unique_cats)

        leaky_categories = []

        for cat in unique_cats:
            cat_mask = original_categories == cat
            train_mask = cat_mask & is_train
            test_mask = cat_mask & ~is_train

            if train_mask.sum() == 0 or test_mask.sum() == 0:
                continue

            # For proper target encoding, test values should be based on train statistics
            train_mean = target[train_mask].mean()
            test_encoded = encoded_features[test_mask]

            # If test encoding exactly matches test target mean, it's leaky
            test_target_mean = target[test_mask].mean()

            if len(test_encoded) > 1 and np.std(test_encoded) < 1e-6:
                # All test samples have same encoded value
                encoded_val = test_encoded[0]

                # Check if it matches test mean (leaky) vs train mean (correct)
                if abs(encoded_val - test_target_mean) < abs(encoded_val - train_mean) * 0.5:
                    leaky_categories.append(cat)

        stats["leaky_categories"] = len(leaky_categories)

        if leaky_categories:
            issues.append(
                f"Possible target encoding leakage in {len(leaky_categories)} categories. "
                f"Test encodings appear to use test target values."
            )

        passed = len(issues) == 0
        return LeakageReport(passed=passed, issues=issues, warnings=warnings, stats=stats)

    def full_audit(
        self,
        features: np.ndarray,
        target: np.ndarray,
        timestamps: list[datetime],
        content_ids: list[str],
        label_timestamps: list[datetime],
        is_train: np.ndarray,
        feature_names: Optional[list[str]] = None,
    ) -> LeakageReport:
        """
        Run full leakage audit on dataset.

        Args:
            features: Feature matrix
            target: Target values
            timestamps: Feature computation timestamps
            content_ids: Content identifiers
            label_timestamps: Label observation timestamps
            is_train: Boolean mask for training samples
            feature_names: Optional feature names

        Returns:
            Combined LeakageReport
        """
        all_issues = []
        all_warnings = []
        all_stats = {}

        # 1. Temporal leakage
        temporal_report = self.check_temporal_leakage(
            timestamps, label_timestamps, content_ids
        )
        all_issues.extend(temporal_report.issues)
        all_warnings.extend(temporal_report.warnings)
        all_stats["temporal"] = temporal_report.stats

        # 2. Train-test split
        train_ids = set(np.array(content_ids)[is_train])
        test_ids = set(np.array(content_ids)[~is_train])
        train_times = [t for t, is_tr in zip(timestamps, is_train) if is_tr]
        test_times = [t for t, is_tr in zip(timestamps, is_train) if not is_tr]

        split_report = self.check_train_test_split(
            train_ids, test_ids, train_times, test_times
        )
        all_issues.extend(split_report.issues)
        all_warnings.extend(split_report.warnings)
        all_stats["split"] = split_report.stats

        # 3. Feature-target correlation
        corr_report = self.check_feature_target_correlation(
            features, target, feature_names
        )
        all_issues.extend(corr_report.issues)
        all_warnings.extend(corr_report.warnings)
        all_stats["correlation"] = corr_report.stats

        passed = len(all_issues) == 0

        return LeakageReport(
            passed=passed,
            issues=all_issues,
            warnings=all_warnings,
            stats=all_stats,
        )


def create_temporal_split(
    timestamps: list[datetime],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    embargo_hours: float = 24.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create temporal train/val/test split with embargo.

    Args:
        timestamps: Sample timestamps
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        embargo_hours: Gap between splits

    Returns:
        Tuple of (train_mask, val_mask, test_mask) boolean arrays
    """
    n = len(timestamps)
    sorted_indices = np.argsort(timestamps)
    sorted_timestamps = [timestamps[i] for i in sorted_indices]

    # Determine split points
    train_end_idx = int(n * train_ratio)
    val_end_idx = int(n * (train_ratio + val_ratio))

    # Apply embargo
    embargo = timedelta(hours=embargo_hours)

    train_cutoff = sorted_timestamps[train_end_idx - 1]
    val_start_min = train_cutoff + embargo
    val_cutoff = sorted_timestamps[val_end_idx - 1]
    test_start_min = val_cutoff + embargo

    # Create masks
    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)

    for i, ts in enumerate(timestamps):
        if ts <= train_cutoff:
            train_mask[i] = True
        elif ts >= val_start_min and ts <= val_cutoff:
            val_mask[i] = True
        elif ts >= test_start_min:
            test_mask[i] = True
        # Samples in embargo periods are excluded

    return train_mask, val_mask, test_mask
