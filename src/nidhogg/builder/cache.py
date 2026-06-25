import hashlib
from pathlib import Path


class BuildCache:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _hash(self, source: str) -> str:
        return hashlib.sha256(source.encode()).hexdigest()[:16]

    def is_cached(self, source: str, output: Path) -> bool:
        if not output.exists():
            return False
        cache_key = self._hash(source)
        stamp = self.cache_dir / f"{cache_key}.stamp"
        return stamp.exists()

    def mark_cached(self, source: str) -> None:
        cache_key = self._hash(source)
        stamp = self.cache_dir / f"{cache_key}.stamp"
        stamp.write_text("cached")
