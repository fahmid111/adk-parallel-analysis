#!/usr/bin/env python3
"""Download and SHA-256 verify the adenylate kinase benchmark dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any


CHUNK_SIZE = 8 * 1024 * 1024


def sha256sum(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest for *path*."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(data_dir: Path) -> dict[str, Any]:
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    with manifest_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def download_file(url: str, destination: Path) -> int:
    """Download *url* atomically and return the number of received bytes."""
    temporary = destination.with_name(f"{destination.name}.part")
    if temporary.exists():
        temporary.unlink()

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "adk-parallel-analysis/0.1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open(
            "wb"
        ) as out:
            status = getattr(response, "status", None)
            if status is not None and not 200 <= status < 300:
                raise RuntimeError(f"HTTP {status} returned for {url}")
            total = response.headers.get("Content-Length")
            expected_bytes = int(total) if total is not None else None
            downloaded_bytes = 0
            while chunk := response.read(CHUNK_SIZE):
                out.write(chunk)
                downloaded_bytes += len(chunk)
                if expected_bytes:
                    percent = 100.0 * downloaded_bytes / expected_bytes
                    print(
                        f"\r  {downloaded_bytes / 2**20:8.1f} MiB "
                        f"of {expected_bytes / 2**20:.1f} MiB ({percent:5.1f}%)",
                        end="",
                        flush=True,
                    )
            if expected_bytes:
                print()
            if downloaded_bytes == 0:
                raise RuntimeError(
                    f"Figshare returned an empty response for {url}; trying the "
                    "next official endpoint."
                )
            if expected_bytes is not None and downloaded_bytes != expected_bytes:
                raise RuntimeError(
                    f"Incomplete response from {url}: expected {expected_bytes} "
                    f"bytes, received {downloaded_bytes}."
                )
        os.replace(temporary, destination)
        return downloaded_bytes
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def obtain_file(record: dict[str, Any], output_dir: Path) -> None:
    destination = output_dir / record["filename"]
    expected_digest = record["sha256"].lower()

    if destination.exists():
        observed_digest = sha256sum(destination)
        if observed_digest == expected_digest:
            print(f"Verified existing file: {destination}")
            return
        raise RuntimeError(
            f"Refusing to overwrite {destination}: expected SHA-256 "
            f"{expected_digest}, observed {observed_digest}. Move or remove the "
            "unexpected file deliberately, then rerun the downloader."
        )

    urls = record.get("download_urls")
    if not isinstance(urls, list) or not urls:
        raise ValueError(f"No download URLs recorded for {record['filename']}")

    errors: list[str] = []
    for url in urls:
        print(f"Downloading {record['filename']} from {url}")
        try:
            downloaded_bytes = download_file(url, destination)
            observed_digest = sha256sum(destination)
            if observed_digest != expected_digest:
                destination.unlink()
                raise RuntimeError(
                    f"Checksum mismatch: expected {expected_digest}, observed "
                    f"{observed_digest}."
                )
        except (OSError, RuntimeError, ValueError) as error:
            errors.append(f"{url}: {error}")
            print(f"  Endpoint failed: {error}", file=sys.stderr)
            continue

        print(f"Downloaded {downloaded_bytes / 2**20:.1f} MiB")
        print(f"Verified SHA-256: {observed_digest}")
        return

    details = "\n  - ".join(errors)
    raise RuntimeError(
        f"All Figshare endpoints failed for {record['filename']}:\n  - {details}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing manifest.json (default: data)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    manifest = load_manifest(data_dir)
    output_dir = data_dir / manifest["dataset"]["output_subdirectory"]
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {manifest['dataset']['title']}")
    print(f"DOI: https://doi.org/{manifest['dataset']['doi']}")
    print(f"License: {manifest['dataset']['license']}")
    print(f"Output directory: {output_dir}")

    for record in manifest["files"]:
        obtain_file(record, output_dir)

    print("All dataset files downloaded and verified successfully.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
