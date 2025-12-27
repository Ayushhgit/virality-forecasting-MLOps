"""
Monitoring layer for virality forecasting.

This module provides:
- Drift detection for features and predictions
- Confidence collapse detection
- Alerting infrastructure
"""

from monitoring.drift_detection import DriftDetector
from monitoring.confidence_collapse import ConfidenceMonitor
from monitoring.alerting import AlertManager, Alert, AlertSeverity

__all__ = [
    "DriftDetector",
    "ConfidenceMonitor",
    "AlertManager",
    "Alert",
    "AlertSeverity",
]
