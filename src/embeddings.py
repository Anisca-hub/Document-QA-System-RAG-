"""
Embedding Generator
Generates vector embeddings from text using sentence transformers.
"""

import logging
import torch
from typing import List, Union
from sentence_transformers import SentenceTransformer
from config.settings import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generate embeddings from text using sentence transformers."""
    
    def __init__(self):
        """Initialize the embedding model."""
        self.config = config.embedding
        
        # Auto-detect device
        if torch.cuda.is_available():
            self.device = "cuda"
            logger.info("Using GPU for embeddings")
        elif torch.backends.mps.is_available():
            self.device = "mps"
            logger.info("Using Apple Silicon GPU for embeddings")
        else:
            self.device = "cpu"
            logger.info("Using CPU for embeddings")
        
        # Load model
        logger.info(f"Loading embedding model: {self.config.model_name}")
        self.model = SentenceTransformer(self.config.model_name, device=self.device)
        logger.info(f"Model loaded successfully. Dimension: {self.config.dimension}")
    
    def encode(self, texts: Union[str, List[str]], show_progress: bool = False) -> Union[List[float], List[List[float]]]:
        """
        Generate embeddings for text(s).
        
        Args:
            texts: Single text string or list of texts
            show_progress: Show progress bar for batch encoding
            
        Returns:
            Embedding vector(s) as list(s) of floats
        """
        if isinstance(texts, str):
            texts = [texts]
            single = True
        else:
            single = False
        
        try:
            # Generate embeddings
            embeddings = self.model.encode(
                texts,
                batch_size=self.config.batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True
            )
            
            # Convert to list format
            embeddings_list = [emb.tolist() for emb in embeddings]
            
            if single:
                return embeddings_list[0]
            return embeddings_list
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def encode_batch(self, texts: List[str], show_progress: bool = True) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.
        
        Args:
            texts: List of text strings
            show_progress: Show progress bar
            
        Returns:
            List of embedding vectors
        """
        return self.encode(texts, show_progress=show_progress)
    
    def get_dimension(self) -> int:
        """Get the embedding dimension."""
        return self.config.dimension
