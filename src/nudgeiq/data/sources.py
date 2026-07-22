"""Retailrocket acquisition and chunked CSV readers."""

import csv
import shutil
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

RETAILROCKET_NAME = "retailrocket"
RETAILROCKET_SOURCE = "https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset"
RETAILROCKET_DOWNLOAD = (
    "https://www.kaggle.com/api/v1/datasets/download/retailrocket/ecommerce-dataset"
)


def download_retailrocket(destination: Path) -> Path:
    """Download and extract the source archive reproducibly; Kaggle access may be required."""
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "retailrocket-ecommerce-dataset.zip"
    if not archive.exists():
        with (
            urllib.request.urlopen(RETAILROCKET_DOWNLOAD) as response,
            archive.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(destination)
    return destination


def read_csv_chunks(path: Path, chunk_size: int = 50_000) -> Iterator[list[dict[str, Any]]]:
    """Read CSV rows in bounded chunks for production-scale source files."""
    with path.open(newline="", encoding="utf-8") as source_file:
        reader = csv.DictReader(source_file)
        chunk: list[dict[str, Any]] = []
        for row in reader:
            chunk.append(dict(row))
            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk
