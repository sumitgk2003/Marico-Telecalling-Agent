import pytest

import agent.llm_agent as llm_agent


@pytest.fixture(autouse=True)
def no_rpm_throttle(monkeypatch):
    """Fake-Gemini tests make many 'requests'; the free-tier throttle would just slow them down."""
    monkeypatch.setattr(llm_agent, "RPM_LIMIT", 10_000)
