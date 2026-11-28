"""Makes sure no access key has been left in the code."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIPPED = {".venv", "venv", ".pytest_cache", "__pycache__", "node_modules", ".git"}   # tools and caches, not our code
PATTERNS = [re.compile(r"sk-[A-Za-z0-9_-]{16,}"), re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}"),
            re.compile(r"(api[_-]?key|secret|token)\s*[:=]\s*['\"][A-Za-z0-9._-]{12,}['\"]", re.I)]


def test_no_keys_in_the_code_or_data():
    for path in ROOT.rglob("*"):
        if (path.is_file() and path.suffix in {".py", ".json", ".html", ".js", ".md", ".txt", ".ini", ".example"}
                and not SKIPPED.intersection(path.parts)):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in PATTERNS:
                assert not pattern.search(text), f"possible secret in {path.relative_to(ROOT)}"


def test_the_key_file_is_ignored_by_git_and_the_example_is_empty():
    assert ".env" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert re.search(r"^LLM_API_KEY=\s*$", (ROOT / ".env.example").read_text(encoding="utf-8"), re.M)
