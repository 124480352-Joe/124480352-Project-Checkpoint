"""Settings, read once from environment variables (see .env.example)."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "example"


def _load_env_file() -> None:
    """Read a .env file if there is one. Values already in the environment win."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class Settings:
    mode: str = "doubles"             # "doubles" or "real"
    data_dir: Path = DATA_DIR
    source_timeout_s: float = 2.0     # time limit for each source
    llm_timeout_s: float = 20.0
    llm_retries: int = 1
    llm_call_budget: int = 200        # most language model calls per debate
    llm_model: str = "model-name-here"   # pinned, so behaviour does not drift
    confidence_cutoff: float = 0.6    # below this a verdict becomes "Not enough evidence"
    max_reason_chars: int = 300
    replay_speed: float = 1.0         # 1.0 = real time, 0 = as fast as possible
    chunk_seconds: float = 2.0
    audio_path: Path = ROOT / "data" / "runtime" / "placeholder_debate.wav"
    db_path: str = ":memory:"


def load_settings() -> Settings:
    _load_env_file()
    return Settings(
        mode=os.environ.get("CHECKPOINT_MODE", "doubles").strip() or "doubles",
        llm_model=os.environ.get("LLM_MODEL", "model-name-here"),
        llm_call_budget=int(os.environ.get("LLM_CALL_BUDGET", "200") or 200),
    )
