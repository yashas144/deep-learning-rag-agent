"""
config.py
=========
Centralised configuration and LLM provider factory.

All settings are loaded from environment variables via pydantic-settings.
No magic numbers or hardcoded values should exist anywhere else in the
codebase — import from here instead.

PEP 8 | OOP | Single Responsibility
"""

from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# config.py lives at:  src/rag_agent/config.py
# parents[0]        =  src/rag_agent/
# parents[1]        =  src/
# parents[2]        =  project root  ← .env lives here
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = _PROJECT_ROOT / ".env"

# Load .env into os.environ immediately at import time.
# This guarantees the key is available regardless of lru_cache timing
# or working directory.
load_dotenv(dotenv_path=_ENV_FILE, override=True)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class LLMProvider(str, Enum):
    """Supported LLM backend providers."""

    GROQ = "groq"
    OLLAMA = "ollama"
    LMSTUDIO = "lmstudio"


class EmbeddingProvider(str, Enum):
    """Supported embedding backend providers."""

    LOCAL = "local"
    OPENAI = "openai"


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    All fields map directly to entries in .env.
    Validation is handled automatically by pydantic-settings.
    """

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM provider
    llm_provider: LLMProvider = LLMProvider.GROQ
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="llama-3.1-8b-instant", alias="GROQ_MODEL")
    ollama_base_url: str = Field(
        default="http://localhost:11434", alias="OLLAMA_BASE_URL"
    )
    ollama_model: str = Field(default="llama3.2", alias="OLLAMA_MODEL")
    lmstudio_base_url: str = Field(
        default="http://localhost:1234/v1", alias="LMSTUDIO_BASE_URL"
    )
    lmstudio_model: str = Field(default="local-model", alias="LMSTUDIO_MODEL")

    # Embeddings
    embedding_provider: EmbeddingProvider = EmbeddingProvider.LOCAL
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL"
    )

    # Vector store
    chroma_db_path: str = Field(default="./data/chroma_db", alias="CHROMA_DB_PATH")
    chroma_collection_name: str = Field(
        default="deep_learning_corpus", alias="CHROMA_COLLECTION_NAME"
    )

    # Retrieval
    retrieval_k: int = Field(default=4, alias="RETRIEVAL_K")
    similarity_threshold: float = Field(
        default=0.3, alias="SIMILARITY_THRESHOLD"
    )
    max_context_tokens: int = Field(
        default=3000, alias="MAX_CONTEXT_TOKENS"
    )

    # Application
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    app_title: str = Field(
        default="Deep Learning Interview Prep Agent", alias="APP_TITLE"
    )
    corpus_dir: str = Field(default="./data/corpus", alias="CORPUS_DIR")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the singleton Settings instance.

    Uses lru_cache so the .env file is only parsed once per process.
    By the time this is called, load_dotenv() has already populated
    os.environ so pydantic-settings reads the correct values.
    """
    return Settings()


# ---------------------------------------------------------------------------
# LLM Factory
# ---------------------------------------------------------------------------


class LLMFactory:
    """
    Creates and returns a configured LangChain chat model based on the
    active LLM_PROVIDER environment variable.

    Swapping providers requires only a .env change — no code changes.

    Example
    -------
    >>> factory = LLMFactory()
    >>> llm = factory.create()
    >>> response = llm.invoke("Explain backpropagation in one sentence.")
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def create(self) -> BaseChatModel:
        provider = self._settings.llm_provider

        if provider == LLMProvider.GROQ:
            return self._create_groq()
        elif provider == LLMProvider.OLLAMA:
            return self._create_ollama()
        elif provider == LLMProvider.LMSTUDIO:
            return self._create_lmstudio()
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

    def _create_groq(self) -> BaseChatModel:
        """
        Create a Groq-backed chat model.

        Interview talking point: Groq uses LPU (Language Processing Unit)
        inference for significantly lower latency than GPU-based inference.
        """
        from langchain_groq import ChatGroq

        if not self._settings.groq_api_key:
            raise EnvironmentError(
                f"GROQ_API_KEY is not set. "
                f"Expected .env at: {_ENV_FILE} "
                f"(exists: {_ENV_FILE.exists()})"
            )
        return ChatGroq(
            api_key=self._settings.groq_api_key,
            model_name=self._settings.groq_model,
            temperature=0.0,
        )

    def _create_ollama(self) -> BaseChatModel:
        """
        Create a locally-hosted Ollama chat model.

        Interview talking point: local inference eliminates data privacy
        concerns and removes API cost and latency entirely.
        """
        from langchain_ollama import ChatOllama

        return ChatOllama(
            base_url=self._settings.ollama_base_url,
            model=self._settings.ollama_model,
            temperature=0.0,
        )

    def _create_lmstudio(self) -> BaseChatModel:
        """
        Create an LM Studio chat model via its OpenAI-compatible local server.

        Interview talking point: OpenAI-compatible APIs allow any
        OpenAI-native tooling to work with self-hosted models without
        code changes — just a base_url swap.
        """
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            base_url=self._settings.lmstudio_base_url,
            model=self._settings.lmstudio_model,
            api_key="lm-studio",
            temperature=0.0,
        )


# ---------------------------------------------------------------------------
# Embedding Factory
# ---------------------------------------------------------------------------


class EmbeddingFactory:
    """
    Creates and returns a configured LangChain embedding model.

    Local embeddings via sentence-transformers require no API key and
    run entirely on CPU — appropriate for development and class use.

    Example
    -------
    >>> factory = EmbeddingFactory()
    >>> embeddings = factory.create()
    >>> vector = embeddings.embed_query("What is backpropagation?")
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def create(self):
        provider = self._settings.embedding_provider

        if provider == EmbeddingProvider.LOCAL:
            return self._create_local()
        elif provider == EmbeddingProvider.OPENAI:
            return self._create_openai()
        else:
            raise ValueError(f"Unsupported embedding provider: {provider}")

    def _create_local(self) -> HuggingFaceEmbeddings:
        """
        Create a local sentence-transformers embedding model.

        Interview talking point: local embeddings mean the corpus content
        never leaves the machine — important for proprietary datasets.
        """
        return HuggingFaceEmbeddings(
            model_name=self._settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _create_openai(self):
        """OpenAI embeddings — requires OPENAI_API_KEY."""
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-small")
