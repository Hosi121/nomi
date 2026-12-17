"""Keep profile evidence durable and large scratch images temporary."""

import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def disposable_card(folder, size):
    """Give mkfs, mcopy and the emulator a path to the same private file."""
    if sys.platform == "linux" and Path("/proc/self/fd").is_dir():
        # A killed runner cannot clean a named multi-GiB image. Keep the
        # inode alive only while this process or its children have it open.
        with tempfile.TemporaryFile(dir=folder) as image:
            image.truncate(size)
            yield Path(f"/proc/{os.getpid()}/fd/{image.fileno()}")
    else:
        with tempfile.NamedTemporaryFile(
            dir=folder, suffix=".img", delete=False
        ) as image:
            path = Path(image.name)
        try:
            with path.open("wb") as image:
                image.truncate(size)
            yield path
        finally:
            path.unlink(missing_ok=True)


def sync_directory(folder):
    """Persist renames on platforms with file descriptors for directories."""
    if hasattr(os, "O_DIRECTORY"):
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def sync_capture(folder):
    # Capture directories are private to one job and contain only regular
    # outputs. Flush UART logs, traces and any binaries before the marker.
    for path in folder.iterdir():
        if path.is_file() and not path.is_symlink():
            with path.open("r+b") as file:
                os.fsync(file.fileno())
    sync_directory(folder)


def publish_record(path, content):
    """Write a completion marker in a dedicated capture directory."""
    sync_capture(path.parent)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / path.name
        with pending.open("xb") as file:
            file.write(content.encode("utf-8"))
            file.flush()
            os.fsync(file.fileno())
        pending.replace(path)
    sync_directory(path.parent)


def publish_folder(staging, output):
    """Move a fully synced SD boot or selected pack into place."""
    sync_capture(staging)
    staging.rename(output)
    sync_directory(output.parent)
