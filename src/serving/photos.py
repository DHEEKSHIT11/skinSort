"""Where case photos are kept: a local folder (development, tests) or a private Cloud Storage bucket.

Cloud Run's disk is wiped on every deploy, so in the cloud set PHOTO_BUCKET to a bucket name;
the service's own account needs read/write on it. Photo names are always built by the server
("<case_id>.jpg"), never taken from the upload.
"""
from pathlib import Path
from typing import Optional

MEDIA_TYPES = {".jpg": "image/jpeg", ".png": "image/png"}


def media_type(name: str) -> str:
    return MEDIA_TYPES.get(Path(name).suffix.lower(), "application/octet-stream")


class LocalPhotos:
    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def save(self, name: str, data: bytes) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)      # created on the first photo, not before
        (self.folder / name).write_bytes(data)

    def load(self, name: str) -> Optional[bytes]:
        path = self.folder / name
        return path.read_bytes() if path.is_file() else None

    def delete(self, name: str) -> None:
        (self.folder / name).unlink(missing_ok=True)


class BucketPhotos:
    """Photos in gs://<bucket>/<prefix><name>. Pass bucket= (a google.cloud.storage Bucket) in tests."""

    def __init__(self, bucket_name: str = "", prefix: str = "case-photos/", bucket=None):
        if bucket is None:
            from google.cloud import storage
            bucket = storage.Client().bucket(bucket_name)
        self.bucket, self.prefix = bucket, prefix

    def save(self, name: str, data: bytes) -> None:
        self.bucket.blob(self.prefix + name).upload_from_string(data, content_type=media_type(name))

    def load(self, name: str) -> Optional[bytes]:
        from google.api_core.exceptions import NotFound
        try:
            return self.bucket.blob(self.prefix + name).download_as_bytes()
        except NotFound:
            return None

    def delete(self, name: str) -> None:
        from google.api_core.exceptions import NotFound
        try:
            self.bucket.blob(self.prefix + name).delete()
        except NotFound:
            pass
