"""Settings, read once from environment variables (see .env.example).

Each AI part can be switched on its own, so a real speech model can run with
the stand-in language model, or the other way round:

    CHECKPOINT_TRANSCRIBER   scripted (default) or whisper
    CHECKPOINT_LLM           standin (default), local or http
"""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "example"

TRANSCRIBER_MODES = ("scripted", "whisper")
LLM_MODES = ("standin", "local", "http")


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
    mode: str = "doubles"             # kept for older settings: "real" means whisper + http
    transcriber_mode: str = "scripted"
    llm_mode: str = "standin"
    data_dir: Path = DATA_DIR
    source_timeout_s: float = 2.0     # time limit for each source
    source_retries: int = 1           # one more try if a source gives an error inside the time limit
    llm_timeout_s: float = 20.0
    llm_retries: int = 1
    llm_call_budget: int = 200        # most language model calls per debate
    llm_model: str = "model-name-here"   # pinned, so behaviour does not drift
    llm_base_url: str = ""
    whisper_model: str = "base"
    confidence_cutoff: float = 0.6    # below this a verdict becomes "Not enough evidence"
    max_reason_chars: int = 300
    replay_speed: float = 1.0         # 1.0 = real time, 0 = as fast as possible
    chunk_seconds: float = 2.0
    audio_path: Path = ROOT / "data" / "runtime" / "placeholder_debate.wav"
    audio_source: str = "file"        # file = play a recording, mic = listen live
    mic_device: str = ""              # blank = the computer's default microphone
    max_live_minutes: float = 30.0    # a live debate stops by itself after this long
    db_path: str = ":memory:"
    demo_controls: bool = False       # shows the "simulate a problem" box on the live page
    outages: tuple = ()               # parts that start switched off (CHECKPOINT_SIMULATE_OUTAGE)


def _choice(name: str, allowed: tuple, default: str) -> str:
    value = (os.environ.get(name, "") or "").strip().lower()
    if value and value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)} (got {value!r})")
    return value or default


def load_settings() -> Settings:
    _load_env_file()
    mode = os.environ.get("CHECKPOINT_MODE", "doubles").strip() or "doubles"
    transcriber = _choice("CHECKPOINT_TRANSCRIBER", TRANSCRIBER_MODES,
                          "whisper" if mode == "real" else "scripted")
    llm = _choice("CHECKPOINT_LLM", LLM_MODES, "http" if mode == "real" else "standin")
    audio = os.environ.get("CHECKPOINT_AUDIO", "").strip()
    live = audio.lower() in ("mic", "microphone")
    default_chunk = 6.0 if live else (10.0 if transcriber == "whisper" else 2.0)   # shorter when listening live
    extra = {"audio_path": ROOT / audio} if audio and not live else {}      # a relative path is taken from the project folder
    return Settings(
        mode=mode,
        transcriber_mode=transcriber,
        llm_mode=llm,
        llm_model=os.environ.get("LLM_MODEL", "model-name-here"),
        llm_base_url=os.environ.get("LLM_BASE_URL", ""),
        llm_call_budget=int(os.environ.get("LLM_CALL_BUDGET", "200") or 200),
        llm_timeout_s=float(os.environ.get("LLM_TIMEOUT_S", "") or (60.0 if llm == "local" else 20.0)),
        whisper_model=os.environ.get("WHISPER_MODEL", "base").strip() or "base",
        chunk_seconds=float(os.environ.get("CHECKPOINT_CHUNK_SECONDS", "") or default_chunk),
        audio_source="mic" if live else "file",
        mic_device=os.environ.get("CHECKPOINT_MIC_DEVICE", "").strip(),
        max_live_minutes=float(os.environ.get("CHECKPOINT_MAX_MINUTES", "") or 30.0),
        demo_controls=os.environ.get("CHECKPOINT_DEMO_CONTROLS", "").strip() in ("1", "true", "yes"),
        outages=tuple(p.strip() for p in os.environ.get("CHECKPOINT_SIMULATE_OUTAGE", "").split(",") if p.strip()),
        **extra,
    )
