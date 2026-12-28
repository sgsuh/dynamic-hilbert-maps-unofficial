"""Extract LiDAR, GPS/IMU, calibration, and label files from KITTI raw archives.

Download the archives from https://www.cvlibs.net/datasets/kitti/raw_data.php (login
required) and put them in the archive folder without unpacking them. Images are
not extracted. Files that already exist with the right size are skipped.
"""

import argparse
import re
import zipfile
from pathlib import Path

WANTED = re.compile(
    r"\d{4}_\d{2}_\d{2}/("
    r"calib_imu_to_velo\.txt"
    r"|\d{4}_\d{2}_\d{2}_drive_\d{4}_sync/("
    r"velodyne_points/data/\d+\.bin"
    r"|oxts/data/\d+\.txt"
    r"|oxts/timestamps\.txt"
    r"|tracklet_labels\.xml))"
)


def extract(archive: Path, output: Path) -> tuple[int, int]:
    """Extract the wanted files; return how many were written and skipped."""
    written = skipped = 0
    with zipfile.ZipFile(archive) as file:
        for info in file.infolist():
            # The full match also rules out paths that leave the output folder.
            if not WANTED.fullmatch(info.filename):
                continue
            target = output / info.filename
            if target.exists() and target.stat().st_size == info.file_size:
                skipped += 1
                continue
            file.extract(info, output)
            written += 1
    return written, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/kitti"))
    parser.add_argument("--output", type=Path, default=Path("data/kitti/raw"))
    args = parser.parse_args()

    archives = sorted(args.archives.glob("*.zip"))
    if not archives:
        raise SystemExit(f"no zip archives in {args.archives}")
    for archive in archives:
        written, skipped = extract(archive, args.output)
        print(f"{archive.name}: {written} files extracted, {skipped} already present")


if __name__ == "__main__":
    main()
