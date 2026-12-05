"""Opt-in publisher for a versioned model artifact and its report.

This command does not run during training. It uploads only when the user
explicitly invokes it with a gs:// registry URI and authenticated GCP runtime.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse


def publish(model: Path, report: Path, registry_uri: str, version: str) -> dict[str, str]:
    parsed = urlparse(registry_uri)
    if parsed.scheme != "gs" or not parsed.netloc:
        raise ValueError("registry_uri must look like gs://bucket/model-prefix")
    try:
        from google.cloud import storage
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional registry dependency with: pip install google-cloud-storage"
        ) from exc

    client = storage.Client()
    bucket = client.bucket(parsed.netloc)
    prefix = parsed.path.strip("/")
    root = "/".join(part for part in (prefix, version) if part)
    model_blob = f"{root}/severity_model.joblib"
    report_blob = f"{root}/metrics.json"
    bucket.blob(model_blob).upload_from_filename(str(model))
    bucket.blob(report_blob).upload_from_filename(str(report), content_type="application/json")
    return {
        "model_uri": f"gs://{parsed.netloc}/{model_blob}",
        "report_uri": f"gs://{parsed.netloc}/{report_blob}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--registry-uri", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.model, args.report, args.registry_uri, args.version), indent=2))


if __name__ == "__main__":
    main()
