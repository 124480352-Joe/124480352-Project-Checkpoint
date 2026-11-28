"""LLM client: the only place that talks to a language model service.

HttpLlmClient works with any service that follows the common "chat completions"
format. The key and address come from environment variables, never from the
code. CallBudget stops a long debate from running up an unexpected bill.
"""
import json
import os
import threading
import time
import urllib.error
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


class HttpLlmClient:
    """Calls a chat-completions style service. Not used in the D2 demo."""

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
        last_error = None
        for attempt in range(self._retries + 1):
            request = urllib.request.Request(self._url, data=body, method="POST", headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as reply:
                    data = json.loads(reply.read().decode("utf-8"))
                return json.loads(data["choices"][0]["message"]["content"])
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as err:
                last_error = err
                time.sleep(0.5 * (attempt + 1))
        raise LlmUnavailable(f"language model request failed: {last_error}")
