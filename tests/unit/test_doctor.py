"""`filing-qa doctor`: reports what each component resolves to and what is missing."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import httpx
import pytest
from typer.testing import CliRunner

from filing_qa.config import reset_config
from filing_qa.doctor import OK, PROBLEM, run_checks

_SUITE_OVERRIDES = (
    "VECTOR_STORE_CONFIG__PROVIDER",
    "CACHE_CONFIG__BACKEND",
    "RERANKER_CONFIG__PROVIDER",
)


@pytest.fixture
def env(monkeypatch):
    def apply(**values):
        for key in (*_SUITE_OVERRIDES, "OPENAI_API_KEY"):
            monkeypatch.delenv(key, raising=False)
        for key, value in values.items():
            monkeypatch.setenv(key, value)
        reset_config()

    yield apply
    reset_config()


def _by_component(checks):
    return {c.component: c for c in checks}


def test_local_profile_offline_is_all_ok(env):
    env(FILING_QA_PROFILE="local")
    checks = _by_component(run_checks(probe=False))
    assert checks["parser"].setting == "pypdf" and checks["parser"].status == OK
    assert checks["vector store"].status == OK and "folder" in checks["vector store"].setting
    assert checks["llm"].status == OK
    assert checks["reranker"].status == "off"
    assert not [c for c in checks.values() if c.status == PROBLEM]


def test_unreachable_model_server_is_reported(env):
    env(FILING_QA_PROFILE="local")
    with patch("filing_qa.doctor.httpx.get", side_effect=httpx.ConnectError("refused")):
        checks = _by_component(run_checks(probe=True))
    server = checks["model server (embeddings + llm)"]
    assert server.status == PROBLEM
    assert "Ollama" in server.detail


def test_reachable_model_server_is_ok(env):
    env(FILING_QA_PROFILE="local")
    with patch("filing_qa.doctor.httpx.get", return_value=MagicMock(status_code=200)):
        checks = _by_component(run_checks(probe=True))
    assert checks["model server (embeddings + llm)"].status == OK


def test_missing_package_is_a_problem_with_install_hint(env, monkeypatch):
    env(FILING_QA_PROFILE="quality")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    checks = _by_component(run_checks(probe=False))
    assert checks["embeddings"].status == PROBLEM
    assert "filing-qa[local-models]" in checks["embeddings"].detail
    assert checks["reranker"].status == PROBLEM


def test_openai_without_key_is_a_problem(env):
    env(VECTOR_STORE_CONFIG__PROVIDER="memory", CACHE_CONFIG__BACKEND="memory")
    checks = _by_component(run_checks(probe=False))
    assert checks["llm"].status == PROBLEM
    assert "OPENAI_API_KEY" in checks["llm"].detail


def test_cli_exits_non_zero_on_problems(env):
    from filing_qa.cli import app

    env(VECTOR_STORE_CONFIG__PROVIDER="memory", CACHE_CONFIG__BACKEND="memory")
    result = CliRunner().invoke(app, ["doctor", "--offline"])
    assert result.exit_code == 1
    assert "problem" in result.output

    env(FILING_QA_PROFILE="local")
    result = CliRunner().invoke(app, ["doctor", "--offline"])
    assert result.exit_code == 0, result.output


def test_llm_server_is_probed_when_embeddings_do_not_use_it(env):
    # quality-like setup: local embeddings, LLM on a local OpenAI-compatible server.
    env(
        FILING_QA_PROFILE="local",
        VECTOR_STORE_CONFIG__EMBEDDING_PROVIDER="local",
    )
    with patch("filing_qa.doctor.httpx.get", side_effect=httpx.ConnectError("refused")):
        checks = _by_component(run_checks(probe=True))
    assert checks["llm server"].status == PROBLEM
