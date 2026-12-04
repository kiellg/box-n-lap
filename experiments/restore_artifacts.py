"""Verify or restore the supplementary ZIP using only the Python standard library."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
from zipfile import BadZipFile, ZipFile


DEFAULT_ARCHIVE = Path("artifacts/box-n-lap-experimental-artifacts.zip")
INVENTORY = "inventory.json"
RESULT_ROOTS = {"results", "figures", "docs"}
PLACEHOLDER_ROOTS = RESULT_ROOTS | {"checkpoints", "data", "models", "notebooks", "src", "tests"}


def digest(stream, destination=None):
    checksum = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        checksum.update(chunk)
        if destination is not None:
            destination.write(chunk)
    return checksum.hexdigest()


def inventory(archive):
    listing = json.loads(archive.read(INVENTORY))
    rows = listing["files"]
    names = [row["path"] for row in rows]
    if (listing["version"] != 1 or not names or not all(isinstance(name, str) for name in names)
            or len(set(name.casefold() for name in names)) != len(names)
            or sorted(archive.namelist()) != sorted([INVENTORY, *names])):
        raise ValueError("The ZIP entries do not match the inventory")
    for row in rows:
        name = row["path"]
        path = PurePosixPath(name)
        if (not path.parts or path.is_absolute() or path.as_posix() != name or "\\" in name
                or ".." in path.parts or PureWindowsPath(name).drive
                or any(PureWindowsPath(part).is_reserved() or ":" in part for part in path.parts)):
            raise ValueError(f"Unsafe archive path: {name}")
        if path.parts[0] not in RESULT_ROOTS and not (
            path.name == ".gitkeep" and path.parts[0] in PLACEHOLDER_ROOTS
        ):
            raise ValueError(f"Path is outside the research artifact directories: {name}")
        if not isinstance(row["tracked"], bool) or row["bytes"] != archive.getinfo(name).file_size:
            raise ValueError(f"Inventory fields differ from the ZIP entry: {name}")
        with archive.open(name) as source:
            if digest(source) != row["sha256"]:
                raise ValueError(f"SHA256 mismatch: {name}")
    return rows


def restore(archive, rows, root):
    # Check all destinations before creating any files.
    root = root.resolve()
    missing = []
    for row in rows:
        destination = root / row["path"]
        if destination.resolve() != destination:
            raise ValueError(f"Refusing to restore through a linked path: {destination}")
        if not destination.exists():
            missing.append((row, destination))
            continue
        with destination.open("rb") as existing:
            if digest(existing) != row["sha256"]:
                raise ValueError(f"Existing file differs from the archive: {destination}")
    for row, destination in missing:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(row["path"]) as source, destination.open("xb") as output:
            if digest(source, output) != row["sha256"]:
                raise ValueError(f"SHA256 mismatch during restoration: {destination}")
    return len(missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--restore", type=Path, metavar="DIRECTORY",
                        help="Restore missing files under this directory, preserving existing files")
    action.add_argument("--list-tracked", action="store_true", help="Print archived tracked paths, one per line")
    args = parser.parse_args()
    try:
        with ZipFile(args.archive) as archive:
            rows = inventory(archive)
            if args.list_tracked:
                for row in rows:
                    if row["tracked"]:
                        print(row["path"])
            elif args.restore is not None:
                count = restore(archive, rows, args.restore)
                print(f"Verified {len(rows)} archived files and restored {count} missing files.")
            else:
                print(f"Verified SHA256 and sizes for all {len(rows)} files in {args.archive}.")
    except (OSError, BadZipFile, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Artifact check failed: {error}\n")


if __name__ == "__main__":
    main()
