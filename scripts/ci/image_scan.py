"""Inspect Docker-save metadata and the uncompressed contents of each layer."""

import argparse
from pathlib import Path
import re
import tarfile

from scripts.ci.check import SECRET


def check_bytes(stream, marker: bytes) -> None:
    tail = b""
    while block := stream.read(65536):
        data = tail + block
        if marker in data or SECRET.search(data):
            raise ValueError("A controlled secret signature was found in an image layer or metadata.")
        tail = data[-max(256, len(marker)):]


def inspect_archive(path: Path, marker: bytes) -> tuple[int, int]:
    with tarfile.open(path) as bundle:
        import json

        manifest = json.load(bundle.extractfile("manifest.json"))
        layers = {part for image in manifest for part in image["Layers"]}
        if not layers:
            raise ValueError("The Docker archive contains no layers.")
        metadata = 0
        for member in bundle.getmembers():
            if not member.isfile():
                continue
            stream = bundle.extractfile(member)
            if stream is None:
                raise ValueError("An archive member could not be read.")
            with stream:
                if member.name in layers:
                    with tarfile.open(fileobj=stream, mode="r|*") as layer:
                        for item in layer:
                            if re.search(r"(^|/)\.env\.b27-ci\.", item.name):
                                raise ValueError("A CI canary path was copied into a build stage.")
                            if item.isfile():
                                contents = layer.extractfile(item)
                                if contents is not None:
                                    with contents:
                                        check_bytes(contents, marker)
                else:
                    metadata += 1
                    check_bytes(stream, marker)
    return len(layers), metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("canary", type=Path)
    args = parser.parse_args()
    marker = args.canary.read_bytes().strip()
    if len(marker) < 32:
        parser.error("Use a generated synthetic canary.")
    layers, files = inspect_archive(args.archive, marker)
    print(f"Scanned {layers} image layers and {files} archive metadata files.")


if __name__ == "__main__":
    main()
