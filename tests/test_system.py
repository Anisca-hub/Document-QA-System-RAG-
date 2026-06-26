"""
Test suite for the Intelligent Document Q&A System
"""

import sys
from pathlib import Path
import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.embeddings import EmbeddingGenerator
from src.document_processor import DocumentProcessor
from config.settings import config


class TestEmbeddings:
    """Test embedding generation."""
    
    def test_embedding_initialization(self):
        """Test that embedding model initializes correctly."""
        embedder = EmbeddingGenerator()
        assert embedder.model is not None
        assert embedder.get_dimension() == config.embedding.dimension
    
    def test_single_text_encoding(self):
        """Test encoding a single text."""
        embedder = EmbeddingGenerator()
        text = "This is a test sentence."
        embedding = embedder.encode(text)
        
        assert isinstance(embedding, list)
        assert len(embedding) == config.embedding.dimension
        assert all(isinstance(x, float) for x in embedding)
    
    def test_batch_encoding(self):
        """Test encoding multiple texts."""
        embedder = EmbeddingGenerator()
        texts = [
            "First test sentence.",
            "Second test sentence.",
            "Third test sentence."
        ]
        embeddings = embedder.encode_batch(texts, show_progress=False)
        
        assert len(embeddings) == 3
        assert all(len(emb) == config.embedding.dimension for emb in embeddings)


class TestDocumentProcessor:
    """Test document processing."""
    
    def test_text_chunking(self):
        """Test text chunking functionality."""
        processor = DocumentProcessor()
        text = "This is a test. " * 100  # Create long text
        
        chunks = processor.chunk_text(text)
        
        assert len(chunks) > 0
        assert all("text" in chunk for chunk in chunks)
        assert all("metadata" in chunk for chunk in chunks)
    
    def test_clean_text(self):
        """Test text cleaning."""
        processor = DocumentProcessor()
        dirty_text = "This   has    extra   spaces."
        clean_text = processor._clean_text(dirty_text)
        
        assert "  " not in clean_text
        assert clean_text == "This has extra spaces."
    
    def test_sentence_splitting(self):
        """Test sentence splitting."""
        processor = DocumentProcessor()
        text = "First sentence. Second sentence! Third sentence?"
        sentences = processor._split_into_sentences(text)
        
        assert len(sentences) == 3


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_embedding_generation(self):
        """Test complete workflow from text to embedding."""
        # Process text
        processor = DocumentProcessor()
        text = "Machine learning is a subset of artificial intelligence."
        chunks = processor.chunk_text(text)
        
        # Generate embeddings
        embedder = EmbeddingGenerator()
        texts = [chunk["text"] for chunk in chunks]
        embeddings = embedder.encode_batch(texts, show_progress=False)
        
        assert len(embeddings) == len(chunks)
        assert all(len(emb) == config.embedding.dimension for emb in embeddings)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
