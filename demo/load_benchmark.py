"""Verify and optionally inspect exact, authorized benchmark inputs."""

import argparse
import hashlib
import pickle
from pathlib import Path


FILES = {
    "car.pkl": ("fc659fd93566177f996e8fdd87ffca0aa3cd9a0c9f65e68ccc14a41c36208532", (450, 50, 111)),
    "ahmed.pkl": ("9c87d91c4e60444ce5269f1bf657f8213073d50a0e1423c1468128191ad991be", (408, 50, 50)),
}
SPLITS = ("train", "validation", "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Path to the authorized car.pkl or ahmed.pkl")
    parser.add_argument("--load", action="store_true", help="Deserialize after verification")
    args = parser.parse_args()
    if args.path.name not in FILES:
        parser.error("expected the original filename car.pkl or ahmed.pkl")

    expected_digest, expected_counts = FILES[args.path.name]
    try:
        with args.path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
            if digest.hexdigest() != expected_digest:
                parser.error("SHA-256 mismatch; obtain the exact benchmark artifact")
            print(f"{args.path.name}: SHA-256 verified")
            if not args.load:
                return
            # Use the same file handle for verification and deserialization.
            stream.seek(0)
            data = pickle.load(stream)
    except (OSError, ImportError, pickle.UnpicklingError, EOFError) as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")

    counts = tuple(len(data[split]) for split in SPLITS)
    if counts != expected_counts:
        parser.error(f"unexpected split counts: {counts}")
    print("Geometries: " + ", ".join(f"{name}={count}" for name, count in zip(SPLITS, counts)))
    first = data["test"][0]
    print(f"First test case: vertices {first['vertices_raw'].shape}, pressure {first['p_raw'].shape}")


if __name__ == "__main__":
    main()
