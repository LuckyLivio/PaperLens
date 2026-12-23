"""Fetch and verify the 2.4 browser examples, excluding all preceding browser inputs."""

from fetch_quality23 import HERE, check_and_fetch

if __name__ == "__main__":
    check_and_fetch("quality24", extra=(HERE / "quality23-sources.json",))
