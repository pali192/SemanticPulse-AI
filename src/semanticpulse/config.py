from pathlib import Path
from typing import Literal

from pydantic import Field, HttpUrl, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    app_host: str = "127.0.0.1"
    app_port: int = Field(8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    elasticsearch_url: HttpUrl = HttpUrl("http://127.0.0.1:9200")
    elasticsearch_index: str = Field(
        "semanticpulse-documents-v1", pattern=r"^[a-z0-9][a-z0-9_-]{0,119}$"
    )
    elasticsearch_username: str = ""
    elasticsearch_password: SecretStr = SecretStr("")
    elasticsearch_verify_certs: bool = True
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: str = Field(
        "c9745ed1d9f207416be6d2e6f8de32d1f16199bf", pattern=r"^[0-9a-f]{40}$"
    )
    embedding_dims: int = Field(384, ge=1, le=4096)
    embedding_device: Literal["cpu", "mps", "cuda"] = "cpu"
    embedding_batch_size: int = Field(32, ge=1, le=128)
    model_cache_dir: Path = Path(".cache/models")
    embedding_local_files_only: bool = True
    search_default_top_k: int = Field(10, ge=1, le=50)
    search_max_top_k: int = Field(50, ge=1, le=50)
    search_candidates: int = Field(50, ge=1, le=500)
    search_ann_candidates: int = Field(200, ge=1, le=1000)
    search_rrf_constant: int = Field(60, ge=1, le=200)
    search_cache_enabled: bool = True
    search_cache_ttl_seconds: int = Field(300, ge=1, le=86400)
    search_cache_max_size: int = Field(256, ge=1, le=2048)
    passage_index: str | None = Field(None, pattern=r"^[a-z0-9][a-z0-9_-]{0,119}$")
    passage_size: int = Field(256, ge=64, le=512)
    passage_overlap: int = Field(32, ge=0, le=128)
    passage_ann_candidates: int = Field(200, ge=1, le=1000)
    evaluation_path: Path = Path("artifacts/latest.json")
    llm_enabled: bool = False
    llm_provider: Literal["disabled", "openai", "anthropic"] = "disabled"
    openai_api_key: SecretStr = SecretStr("")
    openai_model: str = ""
    anthropic_api_key: SecretStr = SecretStr("")
    anthropic_model: str = ""
    llm_timeout_seconds: float = Field(30, gt=0, le=120)
    llm_max_output_tokens: int = Field(1000, ge=16, le=4096)

    @model_validator(mode="after")
    def valid_limits(self) -> "Settings":
        if not (
            self.search_default_top_k
            <= self.search_max_top_k
            <= self.search_candidates
            <= self.search_ann_candidates
        ):
            raise ValueError("Search limits must satisfy default <= max <= candidates <= ANN")
        if self.passage_index == self.elasticsearch_index:
            raise ValueError("The passage index must differ from the document index")
        if self.passage_overlap > self.passage_size // 4:
            raise ValueError("Passage overlap must be at most one quarter of the passage size")
        if self.passage_index and self.passage_ann_candidates < self.search_candidates:
            raise ValueError("Passage ANN candidates must cover the hybrid branch pool")
        if self.elasticsearch_url.username or self.elasticsearch_url.password:
            raise ValueError("Use the separate Elasticsearch credential settings")
        if bool(self.elasticsearch_username) != bool(
            self.elasticsearch_password.get_secret_value()
        ):
            raise ValueError("Set both Elasticsearch username and password")
        return self

    @property
    def model_id(self) -> str:
        return f"{self.embedding_model}@{self.embedding_revision}"


class Unavailable(RuntimeError):
    """A safe, user-facing dependency error."""
