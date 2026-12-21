"""LLM client: the only place that talks to a language model service.

Two real clients are here:
  LocalLlmClient  talks to a small open-source model running on the same
                  computer through Ollama. No key and no cost.
  HttpLlmClient   talks to any online service that follows the common "chat
                  completions" format. The key and address come from
                  environment variables, never from the code.
CallBudget stops a long debate from running up an unexpected bill.
"""
import json
import os
import threading
import time
import urllib.request

from checkpoint.contracts import LlmClient


class LlmUnavailable(RuntimeError):
    """The language model service did not give a usable answer."""


class BudgetExceeded(LlmUnavailable):
    """The call budget for this debate has been used up."""


class CallBudget:
    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._used = 0
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        return self._used

    @property
    def limit(self) -> int:
        return self._limit

    def spend(self) -> None:
        with self._lock:
            if self._used >= self._limit:
                raise BudgetExceeded(f"call budget of {self._limit} used up")
            self._used += 1


class BudgetedLlmClient:
    """Wraps any LlmClient and counts its calls against a budget."""

    def __init__(self, inner: LlmClient, budget: CallBudget) -> None:
        self._inner = inner
        self.budget = budget

    def complete_json(self, system: str, user: str) -> dict:
        self.budget.spend()
        return self._inner.complete_json(system, user)


def parse_model_json(text: str) -> dict:
    """Read the JSON object out of a model's reply.

    Small models often wrap the JSON in a code fence or add a sentence around
    it, so take the part between the first "{" and the last "}"."""
    if not isinstance(text, str):
        raise ValueError("the reply was not text")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("the reply contained no JSON object")
    parsed = json.loads(text[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("the reply was not a JSON object")
    return parsed


def _post_json(url: str, body: bytes, headers: dict, timeout_s: float) -> dict:
    request = urllib.request.Request(url, data=body, method="POST", headers=headers)
    with urllib.request.urlopen(request, timeout=timeout_s) as reply:
        return json.loads(reply.read().decode("utf-8"))


class LocalLlmClient:
    """Calls an open-source model running on this computer through Ollama
    (https://ollama.com). It needs no key and costs nothing, but it is slower
    and less accurate than a large online model, which is why the answer is
    always checked (verifier.check_answer) and a person approves each card."""

    def __init__(self, model: str, base_url: str = "", timeout_s: float = 60.0,
                 retries: int = 1) -> None:
        if not model or model == "model-name-here":
            raise LlmUnavailable("LLM_MODEL is not set (for example: llama3.2:3b)")
        self._url = (base_url or "http://localhost:11434").rstrip("/") + "/api/chat"
        self._model = model
        self._timeout = timeout_s
        self._retries = retries

    def complete_json(self, system: str, user: str) -> dict:
        body = json.dumps({"model": self._model, "stream": False, "format": "json",
                           "options": {"temperature": 0},
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode("utf-8")
        last_error = None
        for attempt in range(self._retries + 1):
            try:
                data = _post_json(self._url, body, {"Content-Type": "application/json"}, self._timeout)
                return parse_model_json(data["message"]["content"])
            except (OSError, KeyError, TypeError, ValueError) as err:
                last_error = err
                time.sleep(0.5 * (attempt + 1))
        raise LlmUnavailable(f"local model request failed: {last_error}")


class HttpLlmClient:
    """Calls an online chat-completions style service. Needs a key."""

    def __init__(self, base_url: str, api_key: str, model: str,
                 timeout_s: float = 20.0, retries: int = 1) -> None:
        if not api_key:
            raise LlmUnavailable("LLM_API_KEY is not set")
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self._model = model
        self._timeout = timeout_s
        self._retries = retries

    @classmethod
    def from_environment(cls, model: str, timeout_s: float, retries: int) -> "HttpLlmClient":
        return cls(os.environ.get("LLM_BASE_URL", ""), os.environ.get("LLM_API_KEY", ""),
                   model, timeout_s, retries)

    def complete_json(self, system: str, user: str) -> dict:
        body = json.dumps({"model": self._model, "temperature": 0,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}
        last_error = None
        for attempt in range(self._retries + 1):
            try:
                data = _post_json(self._url, body, headers, self._timeout)
                return parse_model_json(data["choices"][0]["message"]["content"])
            except (OSError, KeyError, IndexError, TypeError, ValueError) as err:
                last_error = err
                time.sleep(0.5 * (attempt + 1))
        raise LlmUnavailable(f"language model request failed: {last_error}")
