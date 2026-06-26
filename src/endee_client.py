"""
Endee Vector Database Client
Manages connections and operations with the Endee vector database.
"""

import logging
from typing import List, Dict, Any, Optional
from endee import Endee, Precision
from config.settings import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EndeeClient:
    """Client for interacting with Endee vector database."""
    
    def __init__(self):
        """Initialize Endee client with configuration."""
        self.config = config.endee
        self.embedding_dim = config.embedding.dimension
        
        # Initialize client
        if self.config.auth_token:
            self.client = Endee(self.config.auth_token)
        else:
            self.client = Endee()
        
        # Set base URL if custom
        if self.config.base_url != "http://localhost:8080/api/v1":
            self.client.set_base_url(self.config.base_url)
        
        self.index = None
        logger.info(f"Endee client initialized with base URL: {self.config.base_url}")
    
    def create_index(self, force: bool = False) -> bool:
        """
        Create a new vector index.
        
        Args:
            force: If True, delete existing index before creating new one
            
        Returns:
            True if index created successfully
        """
        try:
            # Check if index exists
            response = self.client.list_indexes()
            # Handle different response formats
            if isinstance(response, dict) and 'indexes' in response:
                existing_indexes = response['indexes']
            elif isinstance(response, list):
                existing_indexes = response
            else:
                existing_indexes = []
                
            index_exists = any(idx["name"] == self.config.index_name for idx in existing_indexes)
            
            if index_exists:
                if force:
                    logger.info(f"Deleting existing index: {self.config.index_name}")
                    self.client.delete_index(self.config.index_name)
                else:
                    logger.info(f"Index {self.config.index_name} already exists. Using existing index.")
                    self.index = self.client.get_index(name=self.config.index_name)
                    return True
            
            # Create new index
            logger.info(f"Creating index: {self.config.index_name}")
            precision_map = {
                "BINARY2": getattr(Precision, "BINARY2", None),
                "INT8D": getattr(Precision, "FLOAT32", None),   # Fallback to FLOAT32
                "INT16D": getattr(Precision, "INT16D", None),
                "FLOAT16": getattr(Precision, "FLOAT16", None),
                "FLOAT32": getattr(Precision, "FLOAT32", None),
            }

            # Create new index
            logger.info(f"Creating index: {self.config.index_name}")

            # Use .get() and ensure we don't pass 'None'
            selected_precision = precision_map.get(self.config.precision) or Precision.FLOAT32
            
            self.client.create_index(
                name=self.config.index_name,
                dimension=self.embedding_dim,
                space_type=self.config.space_type,
                precision=selected_precision 
            )
            
            self.index = self.client.get_index(name=self.config.index_name)
            logger.info(f"Index {self.config.index_name} created successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Error creating index: {e}")
            return False
    
    def get_index(self):
        """Get reference to the current index."""
        if self.index is None:
            self.index = self.client.get_index(name=self.config.index_name)
        return self.index
    
    def upsert_vectors(self, vectors: List[Dict[str, Any]]) -> bool:
        """
        Insert or update vectors in the index.
        
        Args:
            vectors: List of vector dictionaries with id, vector, meta, filter
            
        Returns:
            True if successful
        """
        try:
            if self.index is None:
                self.get_index()
            
            self.index.upsert(vectors)
            logger.info(f"Successfully upserted {len(vectors)} vectors")
            return True
            
        except Exception as e:
            logger.error(f"Error upserting vectors: {e}")
            return False
    
    def search(
        self,
        query_vector: List[float],
        top_k: Optional[int] = None,
        filter_conditions: Optional[List[Dict]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors.
        
        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            filter_conditions: Optional filter conditions
            
        Returns:
            List of search results with id, similarity, meta
        """
        try:
            if self.index is None:
                self.get_index()
            
            search_config = config.search
            k = top_k if top_k else search_config.top_k
            
            results = self.index.query(
                vector=query_vector,
                top_k=k,
                ef=search_config.ef,
                include_vectors=search_config.include_vectors,
                filter=filter_conditions
            )
            
            logger.info(f"Search returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Error searching vectors: {e}")
            return []
    
    def delete_vector(self, vector_id: str) -> bool:
        """Delete a vector by ID."""
        try:
            if self.index is None:
                self.get_index()
            
            self.index.delete_vector(vector_id)
            logger.info(f"Deleted vector: {vector_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting vector: {e}")
            return False
    
    def get_vector(self, vector_id: str) -> Optional[Dict[str, Any]]:
        """Get a vector by ID."""
        try:
            if self.index is None:
                self.get_index()
            
            return self.index.get_vector(vector_id)
            
        except Exception as e:
            logger.error(f"Error getting vector: {e}")
            return None
    
    def describe_index(self) -> Dict[str, Any]:
        """Get index information."""
        try:
            if self.index is None:
                self.get_index()
            
            return self.index.describe()
            
        except Exception as e:
            logger.error(f"Error describing index: {e}")
            return {}
    
    def list_indexes(self) -> List[Dict[str, Any]]:
        """List all indexes."""
        try:
            return self.client.list_indexes()
        except Exception as e:
            logger.error(f"Error listing indexes: {e}")
            return []
