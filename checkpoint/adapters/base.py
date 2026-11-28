"""Helpers shared by the adapters."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from checkpoint.contracts import Claim, Evidence, SourceInfo


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def load_records(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_evidence(record: dict, info: SourceInfo) -> Evidence:
    """Turn one stored record into an Evidence item for this source."""
    text = record["text"]
    domain_in_url = record["url"].split("/")[2]
    if domain_in_url != info.domain:
        raise ValueError(f"{record['evidence_id']} is not on {info.domain}")
    return Evidence(
        evidence_id=record["evidence_id"],
        source_id=info.source_id,
        domain=info.domain,
        title=record["title"],
        text=text,
        url=record["url"],
        published=record.get("published") or record.get("datePublished", ""),
        retrieved_at=now_iso(),
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        facts=tuple(record.get("facts", ())),
    )


def keyword_match(claim: Claim, record: dict) -> bool:
    """A record matches when one of its keywords appears in the claim."""
    claim_text = claim.text.lower()
    for fact in record.get("facts", ()):
        if any(k in claim_text for k in fact.get("keywords", ())):
            return True
    return False
