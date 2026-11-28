"""Puts the application together: builds each component and connects them.

This is the one place that decides which implementation is used for each
interface. Everything else only knows about the interfaces in contracts.py.
"""
import json
from dataclasses import dataclass, replace
from typing import Optional

from checkpoint.adapters.council_documents import CouncilDocumentsAdapter
from checkpoint.adapters.fact_checks import FactChecksAdapter
from checkpoint.adapters.statistics import StatisticsAdapter
from checkpoint.audio_ingest import RecordedAudioSource, make_placeholder_recording
from checkpoint.claim_detector import LlmClaimDetector
from checkpoint.contracts import SourceInfo
from checkpoint.debate_runner import DebateRunner
from checkpoint.event_bus import InProcessBus
from checkpoint.llm_client import BudgetedLlmClient, CallBudget, HttpLlmClient
from checkpoint.pipeline import Pipeline
from checkpoint.retriever import ParallelRetriever
from checkpoint.review_service import SqliteReviewStore
from checkpoint.settings import Settings, load_settings
from checkpoint.setup_service import InMemorySetupStore, SetupService
from checkpoint.source_registry import ConfigSourceRegistry
from checkpoint.standins.rule_claim_detector import RuleClaimDetector
from checkpoint.standins.rule_verifier import RuleVerifier
from checkpoint.standins.scripted_transcriber import ScriptedTranscriber
from checkpoint.verifier import LlmVerifier


@dataclass
class Services:
    settings: Settings
    bus: InProcessBus
    setup_store: InMemorySetupStore
    setup: SetupService
    registry: ConfigSourceRegistry
    review: SqliteReviewStore
    pipeline: Pipeline
    runner: DebateRunner


def build_services(settings: Optional[Settings] = None, *, retriever=None, detector=None,
                   verifier=None, transcriber=None, registry=None) -> Services:
    """Build everything. Any part can be swapped by passing it in (used by the tests)."""
    settings = settings or load_settings()
    data = settings.data_dir
    infos = {i["source_id"]: SourceInfo(**i)
             for i in json.loads((data / "catalogue.json").read_text(encoding="utf-8"))}
    if registry is None:
        registry = ConfigSourceRegistry(data / "catalogue.json", {
            "city_stats": StatisticsAdapter(infos["city_stats"], data / "statistics.json"),
            "council_docs": CouncilDocumentsAdapter(infos["council_docs"], data / "council_documents.json"),
            "factchecks": FactChecksAdapter(infos["factchecks"], data / "factchecks.json"),
        })

    if settings.mode == "real":
        llm = BudgetedLlmClient(
            HttpLlmClient.from_environment(settings.llm_model, settings.llm_timeout_s, settings.llm_retries),
            CallBudget(settings.llm_call_budget))
        detector = detector or LlmClaimDetector(llm)
        verifier = verifier or LlmVerifier(llm, settings.confidence_cutoff, settings.max_reason_chars)
    else:
        detector = detector or RuleClaimDetector()
        verifier = verifier or RuleVerifier(settings.confidence_cutoff, settings.max_reason_chars)
    transcriber = transcriber or ScriptedTranscriber(data / "debate_script.json")

    bus = InProcessBus()
    setup_store = InMemorySetupStore()
    review = SqliteReviewStore(settings.db_path)
    pipeline = Pipeline(bus, setup_store, registry, detector,
                        retriever or ParallelRetriever(settings.source_timeout_s), verifier, review)
    setup = SetupService(setup_store, registry, bus)

    script = json.loads((data / "debate_script.json").read_text(encoding="utf-8"))
    seconds = max(line["end_s"] for line in script["lines"]) + settings.chunk_seconds

    def audio():
        if not settings.audio_path.exists():
            make_placeholder_recording(settings.audio_path, seconds)
        return RecordedAudioSource(settings.audio_path, settings.chunk_seconds, settings.replay_speed)

    runner = DebateRunner(bus, setup_store, audio, transcriber, review)
    return Services(settings, bus, setup_store, setup, registry, review, pipeline, runner)


def create_app(services: Optional[Services] = None):
    from checkpoint.gateway import create_gateway
    return create_gateway(services or build_services())
