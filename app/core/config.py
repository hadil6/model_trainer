from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict
class Settings(BaseSettings):
    app_name: str = "Profiling Agent"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    artifacts_dir: str = "artifacts"

    max_upload_mb: int = 50
    sample_seed: int = 42

    mistral_api_key: str = ""
    mistral_endpoint: str = "https://api.mistral.ai/v1/chat/completions"
    mistral_model: str = "mistral-small"
    llm_max_tokens: int = 8192
    llm_timeout_seconds: float = 120.0
    llm_max_retries: int = 3

    request_timeout_seconds: float = 120.0

    # Selection agent settings
    embedding_model: str = "all-MiniLM-L6-v2"
    gpu_vram_gb: int = 4
    gpu_name: str = "NVIDIA GeForce RTX 2050"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
