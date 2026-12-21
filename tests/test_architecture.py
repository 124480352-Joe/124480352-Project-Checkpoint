"""Checks that the code still follows the design: components only talk to each
other through the interfaces, and only the right modules touch outside things."""
import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "checkpoint"

# For each component, the parts of the application it may import. Everything
# else must go through the interfaces in contracts.py.
ALLOWED = {
    "audio_ingest": {"contracts"},
    "transcriber": {"contracts"},
    "claim_detector": {"contracts"},
    "retriever": {"contracts"},
    "verifier": {"contracts"},
    "source_registry": {"contracts"},
    "setup_service": {"contracts"},
    "review_service": {"contracts"},
    "event_bus": {"contracts"},
    "llm_client": {"contracts"},
    "outage": {"contracts"},
    "pipeline": {"contracts"},
    "debate_runner": {"contracts"},
    "gateway": {"review_service", "setup_service"},     # only to turn their errors into replies
    "adapters.base": {"contracts"},
    "adapters.statistics": {"contracts", "adapters.base"},
    "adapters.council_documents": {"contracts", "adapters.base"},
    "adapters.fact_checks": {"contracts", "adapters.base"},
    "standins.scripted_transcriber": {"contracts"},
    "standins.rule_claim_detector": {"contracts", "claim_detector"},
    "standins.rule_verifier": {"contracts", "verifier"},
}


def imports_of(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("checkpoint."):
            found.add(node.module[len("checkpoint."):])
        elif isinstance(node, ast.Import):
            found.update(a.name[len("checkpoint."):] for a in node.names if a.name.startswith("checkpoint."))
    return found


def test_components_only_import_what_the_design_allows():
    for module, allowed in ALLOWED.items():
        path = PACKAGE / (module.replace(".", "/") + ".py")
        assert path.exists(), module
        extra = imports_of(path) - allowed
        assert not extra, f"{module} reaches into {sorted(extra)}"


def test_every_module_is_covered_by_this_check():
    modules = {p.relative_to(PACKAGE).with_suffix("").as_posix().replace("/", ".")
               for p in PACKAGE.rglob("*.py") if p.name != "__init__.py"}
    wiring = {"app", "__main__", "contracts", "settings"}      # these are allowed to see everything
    assert modules - wiring == set(ALLOWED), sorted((modules - wiring) ^ set(ALLOWED))


def test_only_the_llm_client_talks_to_the_network():
    for path in PACKAGE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        uses_network = any(word in text for word in ("urllib.request", "import requests", "import httpx", "import socket"))
        assert uses_network == (path.name == "llm_client.py"), path.name


def test_only_the_gateway_uses_the_web_framework():
    for path in PACKAGE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert ("import flask" in text or "from flask" in text) == (path.name == "gateway.py"), path.name


def test_only_the_review_service_uses_the_database():
    for path in PACKAGE.rglob("*.py"):
        assert ("import sqlite3" in path.read_text(encoding="utf-8")) == (path.name == "review_service.py"), path.name
