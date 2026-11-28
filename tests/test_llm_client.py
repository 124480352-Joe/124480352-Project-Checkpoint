import pytest

from checkpoint.llm_client import (BudgetedLlmClient, BudgetExceeded, CallBudget, HttpLlmClient,
                                   LlmUnavailable)
from tests.fakes import FakeLlm


def test_the_budget_stops_calls_once_it_is_used_up():
    llm = BudgetedLlmClient(FakeLlm({"ok": True}), CallBudget(2))
    llm.complete_json("s", "u")
    llm.complete_json("s", "u")
    with pytest.raises(BudgetExceeded):
        llm.complete_json("s", "u")
    assert llm.budget.used == 2


def test_the_real_client_will_not_start_without_a_key():
    with pytest.raises(LlmUnavailable):
        HttpLlmClient("https://api.example.com/v1", "", "model")


def test_the_key_is_read_from_the_environment_not_the_code(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
    with pytest.raises(LlmUnavailable):
        HttpLlmClient.from_environment("model", 1, 0)
