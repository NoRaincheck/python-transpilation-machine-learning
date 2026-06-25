from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TranspileError:
    message: str
    file: Path | None = None
    line: int | None = None
    col: int | None = None
    context: str = ""

    def __str__(self) -> str:
        loc = f"{self.file}:{self.line}:{self.col}" if self.file else "unknown"
        return f"TranspileError at {loc}: {self.message}"


@dataclass
class TranspileErrorCollection:
    errors: list[TranspileError] = field(default_factory=list)

    def add(self, msg: str, *, file=None, line=None, col=None, ctx=""):
        self.errors.append(TranspileError(msg, file, line, col, ctx))

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def raise_if_errors(self):
        if not self.ok:
            msg = "\n".join(str(e) for e in self.errors)
            raise RuntimeError(f"Transpilation failed:\n{msg}")
