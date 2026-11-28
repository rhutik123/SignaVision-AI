"""Official GTSRB dataset downloader and extractor for SignaVision AI.

Downloads only the three required official GTSRB archives from the ERDA
published archive, verifies file sizes and ZIP integrity, preserves the
original archives under data/raw/archives/, and extracts them into
data/raw/GTSRB/.
"""

from __future__ import annotations

import re
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import urljoin

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402

ARCHIVE_INDEX_URL = (
    "https://sid.erda.dk/public/archives/"
    "daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html"
)

REQUIRED_ARCHIVES = (
    "GTSRB_Final_Training_Images.zip",
    "GTSRB_Final_Test_Images.zip",
    "GTSRB_Final_Test_GT.zip",
)

CONNECT_TIMEOUT = 15
READ_TIMEOUT = 60
CHUNK_SIZE = 1024 * 1024  # 1 MB
MAX_RETRIES = 3


def verify_zip_integrity(zip_path: Path) -> bool:
    """Return True if zip_path is a valid, non-corrupted ZIP archive."""
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad_member = zf.testzip()
            return bad_member is None
    except (zipfile.BadZipFile, OSError):
        return False


def discover_archive_urls(index_url: str = ARCHIVE_INDEX_URL) -> dict[str, str]:
    """Fetch the official ERDA archive page and resolve required ZIP URLs."""
    resp = requests.get(index_url, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
    resp.raise_for_status()
    urls: dict[str, str] = {}
    for name in REQUIRED_ARCHIVES:
        pattern = re.compile(rf'href=["\']([^"\']*{re.escape(name)})["\']')
        match = pattern.search(resp.text)
        if match:
            urls[name] = urljoin(index_url, match.group(1))
        else:
            # Sibling file in the same published archive directory
            urls[name] = urljoin(index_url, name)
    return urls


def download_archive(url: str, dest_path: Path) -> Path:
    """Stream-download an archive with retries, size check, and ZIP verification."""
    if verify_zip_integrity(dest_path):
        print(f"[SKIP] Valid archive already exists: {dest_path.name}")
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"[DOWNLOAD] Attempt {attempt}/{MAX_RETRIES}: {url}")
            with requests.get(
                url,
                stream=True,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
            ) as resp:
                resp.raise_for_status()
                expected_size = int(resp.headers.get("Content-Length", "0") or 0)
                downloaded = 0
                last_pct = -1

                with part_path.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if expected_size > 0:
                            pct = int((downloaded * 100) / expected_size)
                            if pct >= last_pct + 10 or pct == 100:
                                mb_done = downloaded / (1024 * 1024)
                                mb_tot = expected_size / (1024 * 1024)
                                print(
                                    f"  {dest_path.name}: {pct:3d}% "
                                    f"({mb_done:.1f}/{mb_tot:.1f} MB)"
                                )
                                last_pct = pct

            if expected_size > 0 and part_path.stat().st_size != expected_size:
                raise IOError(
                    f"Size mismatch for {dest_path.name}: "
                    f"got {part_path.stat().st_size}, expected {expected_size}"
                )

            if not verify_zip_integrity(part_path):
                raise zipfile.BadZipFile(
                    f"ZIP integrity check failed for {part_path.name}"
                )

            if dest_path.exists():
                dest_path.unlink()
            part_path.rename(dest_path)
            print(f"[OK] Verified and saved: {dest_path}")
            return dest_path

        except Exception as exc:
            last_error = exc
            print(f"[WARN] Attempt {attempt} failed for {dest_path.name}: {exc}")
            if part_path.exists():
                part_path.unlink()
            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)

    raise RuntimeError(
        f"Failed to download {dest_path.name} after {MAX_RETRIES} attempts: {last_error}"
    )


def extract_archive(zip_path: Path, target_dir: Path) -> None:
    """Safely extract a verified ZIP archive into target_dir."""
    if not verify_zip_integrity(zip_path):
        raise zipfile.BadZipFile(f"Refusing to extract invalid archive: {zip_path}")

    target_dir.mkdir(parents=True, exist_ok=True)
    marker = target_dir / f".extracted_{zip_path.stem}"
    if marker.exists():
        print(f"[SKIP] Already extracted: {zip_path.name}")
        return

    print(f"[EXTRACT] {zip_path.name} -> {target_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    marker.write_text("ok\n", encoding="utf-8")
    print(f"[OK] Extracted: {zip_path.name}")


def main() -> int:
    """Download and extract all three official GTSRB archives."""
    settings = get_settings()
    settings.ensure_directories()
    settings.archives_dir.mkdir(parents=True, exist_ok=True)
    settings.gtsrb_dir.mkdir(parents=True, exist_ok=True)

    print(f"Inspecting official GTSRB archive index: {ARCHIVE_INDEX_URL}")
    urls = discover_archive_urls()
    for name, url in urls.items():
        print(f"  {name} -> {url}")

    for name in REQUIRED_ARCHIVES:
        zip_path = settings.archives_dir / name
        download_archive(urls[name], zip_path)
        extract_archive(zip_path, settings.gtsrb_dir)

    print("GTSRB acquisition complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
