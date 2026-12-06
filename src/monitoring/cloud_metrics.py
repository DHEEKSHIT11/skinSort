"""Write the daily monitoring numbers to Google Cloud Monitoring as custom metrics
(custom.googleapis.com/skinsort/<name>), so the dashboard (monitoring/cloud/dashboard.json) charts
them over time. Uses the job's own Google login (Workload Identity in GitHub Actions); no key file.
"""
from datetime import datetime, timezone
from typing import Dict, Optional

PREFIX = "custom.googleapis.com/skinsort/"


def time_series(project: str, values: Dict[str, Optional[float]], now: datetime, prefix: str = PREFIX) -> Dict:
    end = now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"timeSeries": [
        {"metric": {"type": prefix + name}, "resource": {"type": "global", "labels": {"project_id": project}},
         "points": [{"interval": {"endTime": end}, "value": {"doubleValue": float(value)}}]}
        for name, value in sorted(values.items()) if value is not None]}


def write(project: str, values: Dict[str, Optional[float]], now: Optional[datetime] = None, session=None,
          prefix: str = PREFIX) -> int:
    """prefix: PREFIX for live numbers, src.monitoring.simulate.SIM_PREFIX for simulated ones."""
    body = time_series(project, values, now or datetime.now(timezone.utc), prefix)
    if not body["timeSeries"]:
        return 0
    if session is None:
        import google.auth
        from google.auth.transport.requests import AuthorizedSession
        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/monitoring.write"])
        session = AuthorizedSession(credentials)
    response = session.post(f"https://monitoring.googleapis.com/v3/projects/{project}/timeSeries", json=body, timeout=30)
    response.raise_for_status()
    return len(body["timeSeries"])
