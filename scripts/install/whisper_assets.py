"""Install pinned whisper.cpp sources and verified models; never run during processing."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path

MANIFEST = Path(__file__).with_name("whisper-assets.json")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def download(asset, destination):
    """Verify existing files too; publish only a completely verified download."""
    if destination.exists():
        if digest(destination) != asset["sha256"]:
            raise ValueError(f"Checksum mismatch: {destination}; existing file preserved")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            with urllib.request.urlopen(asset["url"], timeout=120) as source:
                while block := source.read(1024 * 1024):
                    output.write(block)
        temporary = Path(temporary)
        if digest(temporary) != asset["sha256"]:
            raise ValueError(f"Checksum mismatch: {destination.name}; download rejected")
        if destination.exists():
            raise FileExistsError(f"Destination appeared during download: {destination}")
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def checkout(home, source):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(home), *args], text=True).strip()

    fresh = not home.exists()
    if fresh:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--no-checkout", source["url"], str(home)], check=True
        )
    origin = git("remote", "get-url", "origin").removesuffix(".git")
    if origin != source["url"].removesuffix(".git"):
        raise ValueError("Existing checkout has a different origin; choose a new WHISPER_HOME")
    if not fresh and git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Existing checkout has tracked modifications; choose a new WHISPER_HOME")
    git("fetch", "--depth", "1", "origin", source["revision"])
    git("checkout", "--detach", source["revision"])
    if git("rev-parse", "HEAD") != source["revision"]:
        raise ValueError("Source revision verification failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    # Reject unsupported selections before touching the checkout or network.
    assets = [(name, manifest["models"][name]) for name in args.model]
    checkout(args.home, manifest["source"])
    for name, asset in assets:
        print(f"Verifying pinned model: {name}", flush=True)
        download(asset, args.home / "models" / name)


if __name__ == "__main__":
    main()
