"""
Alerting infrastructure for production monitoring.

Sends alerts through various channels when issues are detected.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class AlertSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class Alert:
    """An alert to be sent."""
    id: str
    title: str
    message: str
    severity: AlertSeverity
    source: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict = field(default_factory=dict)
    resolved: bool = False
    resolved_at: Optional[datetime] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "message": self.message,
            "severity": self.severity.value,
            "source": self.source,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "resolved": self.resolved,
        }


class AlertChannel:
    """Base class for alert channels."""

    def send(self, alert: Alert) -> bool:
        raise NotImplementedError


class SlackChannel(AlertChannel):
    """Send alerts to Slack."""

    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url

    def send(self, alert: Alert) -> bool:
        try:
            import httpx

            color = {
                AlertSeverity.INFO: "#36a64f",
                AlertSeverity.WARNING: "#ff9800",
                AlertSeverity.CRITICAL: "#ff0000",
            }.get(alert.severity, "#808080")

            payload = {
                "attachments": [{
                    "color": color,
                    "title": f"[{alert.severity.value.upper()}] {alert.title}",
                    "text": alert.message,
                    "fields": [
                        {"title": "Source", "value": alert.source, "short": True},
                        {"title": "Time", "value": alert.timestamp.isoformat(), "short": True},
                    ],
                }]
            }

            response = httpx.post(self.webhook_url, json=payload, timeout=10)
            return response.status_code == 200

        except Exception as e:
            logger.error(f"Failed to send Slack alert: {e}")
            return False


class PagerDutyChannel(AlertChannel):
    """Send alerts to PagerDuty."""

    def __init__(self, routing_key: str):
        self.routing_key = routing_key

    def send(self, alert: Alert) -> bool:
        try:
            import httpx

            severity_map = {
                AlertSeverity.INFO: "info",
                AlertSeverity.WARNING: "warning",
                AlertSeverity.CRITICAL: "critical",
            }

            payload = {
                "routing_key": self.routing_key,
                "event_action": "trigger",
                "dedup_key": alert.id,
                "payload": {
                    "summary": f"{alert.title}: {alert.message}",
                    "severity": severity_map.get(alert.severity, "warning"),
                    "source": alert.source,
                    "timestamp": alert.timestamp.isoformat(),
                    "custom_details": alert.metadata,
                },
            }

            response = httpx.post(
                "https://events.pagerduty.com/v2/enqueue",
                json=payload,
                timeout=10,
            )
            return response.status_code == 202

        except Exception as e:
            logger.error(f"Failed to send PagerDuty alert: {e}")
            return False


class LogChannel(AlertChannel):
    """Log alerts (for testing/development)."""

    def send(self, alert: Alert) -> bool:
        log_method = {
            AlertSeverity.INFO: logger.info,
            AlertSeverity.WARNING: logger.warning,
            AlertSeverity.CRITICAL: logger.critical,
        }.get(alert.severity, logger.info)

        log_method(f"ALERT [{alert.severity.value}] {alert.title}: {alert.message}")
        return True


class AlertManager:
    """
    Manages alert routing and deduplication.

    Features:
    - Multiple alert channels
    - Alert deduplication
    - Severity-based routing
    - Alert history tracking
    """

    def __init__(self):
        self._channels: Dict[str, AlertChannel] = {}
        self._alert_history: List[Alert] = []
        self._active_alerts: Dict[str, Alert] = {}
        self._severity_routes: Dict[AlertSeverity, List[str]] = {
            AlertSeverity.INFO: ["log"],
            AlertSeverity.WARNING: ["log", "slack"],
            AlertSeverity.CRITICAL: ["log", "slack", "pagerduty"],
        }

    def add_channel(self, name: str, channel: AlertChannel) -> None:
        """Add an alert channel."""
        self._channels[name] = channel
        logger.info(f"Added alert channel: {name}")

    def set_routing(self, severity: AlertSeverity, channels: List[str]) -> None:
        """Set which channels receive alerts of given severity."""
        self._severity_routes[severity] = channels

    def send_alert(self, alert: Alert) -> int:
        """
        Send an alert through appropriate channels.

        Returns number of successful sends.
        """
        # Deduplication: check if same alert is already active
        if alert.id in self._active_alerts:
            existing = self._active_alerts[alert.id]
            if not existing.resolved:
                logger.debug(f"Suppressing duplicate alert: {alert.id}")
                return 0

        # Track alert
        self._active_alerts[alert.id] = alert
        self._alert_history.append(alert)

        # Get channels for this severity
        channel_names = self._severity_routes.get(alert.severity, ["log"])

        success_count = 0
        for name in channel_names:
            if name in self._channels:
                if self._channels[name].send(alert):
                    success_count += 1

        return success_count

    def resolve_alert(self, alert_id: str) -> bool:
        """Mark an alert as resolved."""
        if alert_id in self._active_alerts:
            alert = self._active_alerts[alert_id]
            alert.resolved = True
            alert.resolved_at = datetime.now(timezone.utc)
            return True
        return False

    def get_active_alerts(self) -> List[Alert]:
        """Get all unresolved alerts."""
        return [a for a in self._active_alerts.values() if not a.resolved]

    def get_alert_history(self, limit: int = 100) -> List[Alert]:
        """Get recent alert history."""
        return self._alert_history[-limit:]


# Convenience functions

def create_drift_alert(feature_name: str, psi: float, threshold: float) -> Alert:
    """Create alert for feature drift."""
    import uuid
    return Alert(
        id=f"drift_{feature_name}_{datetime.now(timezone.utc):%Y%m%d%H%M}",
        title=f"Feature Drift Detected: {feature_name}",
        message=f"PSI={psi:.4f} exceeds threshold {threshold:.4f}",
        severity=AlertSeverity.WARNING,
        source="drift_detector",
        metadata={"feature": feature_name, "psi": psi, "threshold": threshold},
    )


def create_confidence_alert(status: str, details: dict) -> Alert:
    """Create alert for confidence issues."""
    import uuid
    return Alert(
        id=f"confidence_{datetime.now(timezone.utc):%Y%m%d%H%M}",
        title=f"Confidence Issue: {status}",
        message=str(details),
        severity=AlertSeverity.CRITICAL if "collapse" in status.lower() else AlertSeverity.WARNING,
        source="confidence_monitor",
        metadata=details,
    )
