import pytest

from semanticpulse.config import Settings

REAL_ENV = {
    "elasticsearch_url",
    "elasticsearch_username",
    "elasticsearch_password",
    "elasticsearch_verify_certs",
    "model_cache_dir",
}


@pytest.fixture(autouse=True)
def isolate_application_settings(monkeypatch, request):
    """Use explicit test configuration, including when a developer has enabled an LLM."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    allowed = REAL_ENV if request.node.get_closest_marker("real") else set()
    for field in Settings.model_fields.keys() - allowed:
        monkeypatch.delenv(field.upper(), raising=False)
