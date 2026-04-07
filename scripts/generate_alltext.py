"""Generate alltext.txt containing all project source files."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXTENSIONS = {".py", ".md", ".toml", ".cfg", ".yaml", ".yml", ".json"}

SKIP_DIRS = {
    "node_modules", "__pycache__", ".git", "checkpoints", "replays",
    "venv", ".venv", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "agent-transcripts", "terminals",
}

MAX_FILE_BYTES = 100_000


def _should_skip_dir(name: str) -> bool:
    return name in SKIP_DIRS or name.endswith(".egg-info")


def main() -> None:
    output = PROJECT_ROOT / "alltext.txt"
    total_files = 0
    total_lines = 0

    with open(output, "w", encoding="utf-8") as out:
        for path in sorted(PROJECT_ROOT.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix not in EXTENSIONS:
                continue
            if any(_should_skip_dir(p) for p in path.relative_to(PROJECT_ROOT).parts):
                continue
            if path.stat().st_size > MAX_FILE_BYTES:
                continue

            rel = path.relative_to(PROJECT_ROOT).as_posix()
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, PermissionError):
                continue

            lines = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
            out.write(f"{'=' * 10} {rel} {'=' * 10}\n")
            out.write(text)
            if text and not text.endswith("\n"):
                out.write("\n")

            total_files += 1
            total_lines += lines

    print(f"Written to {output}")
    print(f"Total files: {total_files}")
    print(f"Total lines: {total_lines}")


if __name__ == "__main__":
    main()
