#!/usr/bin/env python3
"""Download and verify the pretrained CIFAR-10 VGG11-BN checkpoint.

Downloads the author-linked weights archive, extracts state_dicts/vgg11_bn.pt,
verifies the SHA256 checksum, and saves it to checkpoints/vgg11_bn.pt.

Usage:
    python -m splitnet.tools.download_checkpoint
    python -m splitnet.tools.download_checkpoint --dest checkpoints/vgg11_bn.pt
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
import zipfile

EXPECTED_SHA256 = "b92b952ecd5337b132bbdd668e25974308e7733e9b4cb2fa8677591d21d5c0d1"
ARCHIVE_URL = (
    "https://drive.usercontent.google.com/download?"
    "id=17fmN8eQdLpq2jIMQ_X0IXDPXfI9oVWgq&export=download&confirm=t"
)
MEMBER_NAME = "state_dicts/vgg11_bn.pt"


def compute_checksum(path: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def download_with_progress(url: str, dest_path: Path):
    """Download url to dest_path with progress printing."""
    print(f"Downloading from Google Drive archive (~933 MB)...")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "SplitNet-Downloader/1.0"},
    )

    with urllib.request.urlopen(req) as response, open(dest_path, "wb") as out_file:
        total_size = response.headers.get("Content-Length")
        total_bytes = int(total_size) if total_size else None
        downloaded = 0
        last_pct = -1

        while True:
            chunk = response.read(1024 * 1024)  # 1 MB chunks
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)

            if total_bytes:
                pct = int(downloaded * 100 / total_bytes)
                if pct != last_pct and pct % 10 == 0:
                    last_pct = pct
                    mb_down = downloaded / (1024 * 1024)
                    mb_total = total_bytes / (1024 * 1024)
                    print(f"  {pct}% ({mb_down:.1f} MB / {mb_total:.1f} MB)", flush=True)
            else:
                if downloaded % (50 * 1024 * 1024) == 0:
                    print(f"  Downloaded {downloaded / (1024 * 1024):.1f} MB...", flush=True)

    print("Download complete.")


def get_checkpoint(dest: Path, force: bool = False):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Check if existing checkpoint is already valid
    if dest.is_file() and not force:
        print(f"Checking existing file at {dest}...")
        current_sha = compute_checksum(dest)
        if current_sha == EXPECTED_SHA256:
            print(f"Checkpoint already exists and is verified (SHA256: {current_sha}).")
            return dest
        print(f"Existing file SHA256 mismatch ({current_sha} != {EXPECTED_SHA256}). Re-downloading...")

    # Download archive to /tmp (scratch space) to avoid user disk quota limits
    tmp_parent = Path("/tmp") if Path("/tmp").is_dir() and os.access("/tmp", os.W_OK) else None
    with tempfile.TemporaryDirectory(dir=tmp_parent) as tmpdir:
        tmp_zip = Path(tmpdir) / "state_dicts.zip"
        download_with_progress(ARCHIVE_URL, tmp_zip)

        print(f"Extracting '{MEMBER_NAME}' from archive...")
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            members = zf.namelist()
            matching = [m for m in members if m.endswith("vgg11_bn.pt")]
            if not matching:
                raise RuntimeError(
                    f"Could not find 'vgg11_bn.pt' in archive. Members: {members[:10]}"
                )
            target_member = matching[0]

            tmp_extracted = Path(tmpdir) / "extracted_vgg11_bn.pt"
            with zf.open(target_member) as source, open(tmp_extracted, "wb") as target:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    target.write(block)

        print(f"Verifying SHA256 checksum...")
        extracted_sha = compute_checksum(tmp_extracted)
        if extracted_sha != EXPECTED_SHA256:
            raise ValueError(
                f"Checksum mismatch!\nExpected: {EXPECTED_SHA256}\nGot:      {extracted_sha}"
            )

        # Move into place atomically
        tmp_extracted.replace(dest)
        print(f"Successfully verified and saved checkpoint to: {dest}")
        print(f"SHA256: {extracted_sha}")

    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("checkpoints/vgg11_bn.pt"),
        help="Destination path for vgg11_bn.pt",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if destination file exists and is valid",
    )
    args = parser.parse_args()

    try:
        get_checkpoint(args.dest, force=args.force)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
