from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvConfigAdapter(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # Environment
    env: str = "development"

    # Database configuration
    db_host: str = "localhost"
    db_name: str = "rag_db"
    db_user: str = "rag_user"
    db_pass: str = "rag_password"
    db_port: int = 5432

    # Model configuration
    ollama_host: str = "http://localhost:11434"
    embedding_model_name: str = "nomic-embed-text:v1.5"
    chat_model_name: str = "mistral"
    vector_threshold: float = 0.35

    def get_database_url(self) -> str:
        """
        PostgresSQL connection URL.
        """
        return f"postgresql://{self.db_user}:{self.db_pass}@{self.db_host}:{self.db_port}/{self.db_name}"

    def is_production(self) -> bool:
        """
        Check if running in a production environment.
        """
        return self.env.lower() == "production"
