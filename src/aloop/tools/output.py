"""Bound model-visible output while retaining a searchable local artifact."""
from __future__ import annotations

import tempfile
from pathlib import Path


class OutputBuffer:
    def __init__(self, directory: Path, *, inline_bytes: int = 20_000, file_bytes: int = 16 * 1024**2):
        directory.mkdir(parents=True, exist_ok=True)
        self.file = tempfile.NamedTemporaryFile(prefix="output-", suffix=".txt", dir=directory, delete=False)
        self.path = Path(self.file.name)
        self.inline_bytes = inline_bytes
        self.file_bytes = file_bytes
        self.total = 0
        self.head = bytearray()
        self.tail = bytearray()

    def write(self, data: bytes) -> None:
        room = max(0, self.file_bytes - self.total)
        self.file.write(data[:room])
        self.head.extend(data[:max(0, self.inline_bytes - len(self.head))])
        self.tail.extend(data)
        del self.tail[:-self.inline_bytes // 2]
        self.total += len(data)

    def finish(self) -> str:
        self.file.close()
        if self.total <= self.inline_bytes:
            self.path.unlink(missing_ok=True)
            return self.head.decode("utf-8", "replace")
        half = self.inline_bytes // 2
        preview = self.head[:half].decode("utf-8", "replace") + "\n... [middle omitted] ...\n" + self.tail.decode("utf-8", "replace")
        retention = "Full output" if self.total <= self.file_bytes else f"First {self.file_bytes} bytes (file limit reached)"
        return f"{preview}\n[{self.total} bytes total. {retention} saved to {self.path}. Search it or read a small range.]"
