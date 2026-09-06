"""Stage outputs flushed to disk the moment each stage finishes.

Paid work must survive a later failure: an LLM stage that dies (402 out of credits,
network drop, timeout) must not take the ElevenLabs transcript with it. Each stage
writes its own file before the next stage starts; `notes.md` remains the assembled
final document.
"""

import sys
from pathlib import Path


class RunArtifacts:
    """Writes per-stage files into the run directory, newest stage last."""

    def __init__(self, directory: Path, prefix: str = "") -> None:
        self.directory = Path(directory)
        self.prefix = prefix
        self.written: list[Path] = []

    def write(self, name: str, content: str) -> Path | None:
        """Write one stage output. Returns the path, or None if it could not be written."""
        path = self.directory / f"{self.prefix}{name}"
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
        except OSError as e:
            print(f"  WARNING: could not write {path}: {e}", file=sys.stderr)
            return None
        self.written.append(path)
        print(f"  Saved: {path}")
        return path

    def report_preserved(self, stream=sys.stderr) -> None:
        """Print what survived — used when a later stage crashes."""
        if not self.written:
            print("No stage outputs were written before the failure.", file=stream)
            return
        print("Stage outputs preserved on disk:", file=stream)
        for p in self.written:
            print(f"  {p}", file=stream)
