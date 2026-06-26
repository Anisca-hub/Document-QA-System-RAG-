"""
Configuration management for the Intelligent Document Q&A System.
Loads settings from environment variables with sensible defaults.
"""

import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class EndeeConfig:
    """Endee vector database configuration."""
    base_url: str = os.getenv("ENDEE_BASE_URL", "http://localhost:8080/api/v1")
    auth_token: Optional[str] = os.getenv("ENDEE_AUTH_TOKEN", None)
    index_name: str = os.getenv("INDEX_NAME", "intelligent_doc_qa")
    space_type: str = os.getenv("SPACE_TYPE", "cosine")
    precision: str = os.getenv("PRECISION", "INT8D")


@dataclass
class EmbeddingConfig:
    """Embedding model configuration."""
    model_name: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "384"))
    batch_size: int = 32
    device: str = "cpu"  # Will auto-detect GPU if available


@dataclass
class DocumentConfig:
    """Document processing configuration."""
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    supported_formats: tuple = (".txt", ".pdf", ".docx", ".md")


@dataclass
class SearchConfig:
    """Search configuration."""
    top_k: int = int(os.getenv("TOP_K", "5"))
    ef: int = 128
    include_vectors: bool = False


@dataclass
class LLMConfig:
    """LLM configuration for answer generation."""
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY", None)
    model: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: int = 500


class Config:
    """Main configuration class."""
    
    def __init__(self):
        self.endee = EndeeConfig()
        self.embedding = EmbeddingConfig()
        self.document = DocumentConfig()
        self.search = SearchConfig()
        self.llm = LLMConfig()
    
    def __repr__(self):
        return (
            f"Config(\n"
            f"  Endee: {self.endee}\n"
            f"  Embedding: {self.embedding}\n"
            f"  Document: {self.document}\n"
            f"  Search: {self.search}\n"
            f"  LLM: {self.llm}\n"
            f")"
        )


# Global config instance
config = Config()
