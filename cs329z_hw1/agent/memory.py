"""One UTF-8 file per remembered fact, scoped to the configured directory."""

from hashlib import sha256
from pathlib import Path

from cs329z_hw1.pipelines.bm25 import build_index, search


class MemoryStore:
    def __init__(self, directory: Path | None) -> None:
        self.directory = Path(directory).resolve() if directory is not None else None

    def remember(self, fact: str) -> str:
        if self.directory is None:
            raise ValueError("Persistent memory is disabled; configure memory_dir first.")
        fact = fact.strip()
        if not fact:
            raise ValueError("Cannot remember an empty fact.")
        self.directory.mkdir(parents=True, exist_ok=True)
        name = sha256(fact.encode("utf-8")).hexdigest() + ".txt"
        path = self.directory / name
        if path.is_symlink():
            raise ValueError("Memory files must not be symbolic links.")
        path.write_text(fact, encoding="utf-8")
        return "Remembered: " + fact

    def recall(self, query: str) -> str:
        if self.directory is None or not self.directory.exists():
            return "No matching memories found."
        facts = [p.read_text(encoding="utf-8") for p in sorted(self.directory.glob("*.txt"))
                 if p.is_file() and not p.is_symlink()]
        hits = search(build_index(facts), query, 5)
        return "\n".join(facts[i] for i, _ in hits) or "No matching memories found."
