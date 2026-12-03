"""Write a deterministic submission zip.

create_system is fixed to 3 (Unix) and the timestamp is fixed to 1980-01-01.
Without the system field, a zip built on Windows and the same bytes built on
Linux hash differently, because that byte sits in the local file header.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path


def build_zip(src: Path, dest: Path) -> str:
    files = sorted(path for path in src.rglob("*") if path.is_file())
    if not files:
        raise SystemExit(f"no files under {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w") as archive:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(src).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic zip for one agent directory.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    digest = build_zip(args.source, args.out)
    print(f"sha256 {digest}")
    print(f"bytes {args.out.stat().st_size}")


if __name__ == "__main__":
    main()
