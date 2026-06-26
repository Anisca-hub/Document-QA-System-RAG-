"""
RAG System - Retrieval Augmented Generation
Main orchestrator for document ingestion and question answering.
"""

import logging
import hashlib
from typing import List, Dict, Any, Optional
from datetime import datetime

from src.endee_client import EndeeClient
from src.embeddings import EmbeddingGenerator
from src.document_processor import DocumentProcessor
from config.settings import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGSystem:
    """Retrieval Augmented Generation system using Endee vector database."""
    
    def __init__(self):
        """Initialize the RAG system components."""
        logger.info("Initializing RAG System...")
        
        self.endee_client = EndeeClient()
        self.embedder = EmbeddingGenerator()
        self.doc_processor = DocumentProcessor()
        
        logger.info("RAG System initialized successfully!")
    
    def initialize_index(self, force: bool = False) -> bool:
        """
        Initialize the vector index.
        
        Args:
            force: Force recreation of index
            
        Returns:
            True if successful
        """
        return self.endee_client.create_index(force=force)
    
    def ingest_document(self, file_path: str, metadata: Dict[str, Any] = None) -> bool:
        """
        Ingest a single document into the system.
        
        Args:
            file_path: Path to document
            metadata: Optional metadata
            
        Returns:
            True if successful
        """
        try:
            logger.info(f"Ingesting document: {file_path}")
            
            # Process document into chunks
            chunks = self.doc_processor.process_document(file_path, metadata)
            
            if not chunks:
                logger.warning(f"No chunks created from document: {file_path}")
                return False
            
            # Generate embeddings for all chunks
            texts = [chunk["text"] for chunk in chunks]
            embeddings = self.embedder.encode_batch(texts, show_progress=True)
            
            # Prepare vectors for Endee
            vectors = []
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                # Create unique ID
                chunk_id = self._generate_chunk_id(file_path, i)
                
                # Prepare metadata
                meta = {
                    "text": chunk["text"],
                    "char_count": chunk["char_count"],
                    "chunk_index": i,
                    "ingestion_time": datetime.now().isoformat(),
                    **chunk["metadata"]
                }
                
                # Prepare filter (for filtering during search)
                filter_data = {
                    "source": chunk["metadata"].get("source", "unknown"),
                    "filename": chunk["metadata"].get("filename", "unknown")
                }
                
                vectors.append({
                    "id": chunk_id,
                    "vector": embedding,
                    "meta": meta,
                    "filter": filter_data
                })
            
            # Upsert to Endee
            success = self.endee_client.upsert_vectors(vectors)
            
            if success:
                logger.info(f"Successfully ingested {len(vectors)} chunks from {file_path}")
            
            return success
            
        except Exception as e:
            logger.error(f"Error ingesting document: {e}")
            return False
    
    def ingest_directory(self, directory_path: str) -> bool:
        """
        Ingest all documents from a directory.
        
        Args:
            directory_path: Path to directory
            
        Returns:
            True if all documents ingested successfully
        """
        try:
            logger.info(f"Ingesting documents from directory: {directory_path}")
            
            # Process all documents
            all_chunks = self.doc_processor.process_directory(directory_path)
            
            if not all_chunks:
                logger.warning(f"No chunks created from directory: {directory_path}")
                return False
            
            # Generate embeddings
            texts = [chunk["text"] for chunk in all_chunks]
            logger.info(f"Generating embeddings for {len(texts)} chunks...")
            embeddings = self.embedder.encode_batch(texts, show_progress=True)
            
            # Prepare vectors
            vectors = []
            for i, (chunk, embedding) in enumerate(zip(all_chunks, embeddings)):
                chunk_id = self._generate_chunk_id(chunk["metadata"]["source"], chunk["metadata"].get("chunk_index", i))
                
                meta = {
                    "text": chunk["text"],
                    "char_count": chunk["char_count"],
                    "ingestion_time": datetime.now().isoformat(),
                    **chunk["metadata"]
                }
                
                filter_data = {
                    "source": chunk["metadata"].get("source", "unknown"),
                    "filename": chunk["metadata"].get("filename", "unknown")
                }
                
                vectors.append({
                    "id": chunk_id,
                    "vector": embedding,
                    "meta": meta,
                    "filter": filter_data
                })
            
            # Upsert in batches
            batch_size = 100
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                self.endee_client.upsert_vectors(batch)
                logger.info(f"Ingested batch {i // batch_size + 1}/{(len(vectors) + batch_size - 1) // batch_size}")
            
            logger.info(f"Successfully ingested {len(vectors)} chunks from directory")
            return True
            
        except Exception as e:
            logger.error(f"Error ingesting directory: {e}")
            return False
    
    def search(self, query: str, top_k: int = None, filter_by: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query
            top_k: Number of results
            filter_by: Optional filter conditions
            
        Returns:
            List of relevant documents with similarity scores
        """
        try:
            logger.info(f"Searching for: {query}")
            
            # Generate query embedding
            query_embedding = self.embedder.encode(query)
            
            # Search in Endee
            results = self.endee_client.search(
                query_vector=query_embedding,
                top_k=top_k,
                filter_conditions=filter_by
            )
            
            # Format results
            formatted_results = []
            for result in results:
                formatted_results.append({
                    "id": result["id"],
                    "text": result.get("meta", {}).get("text", ""),
                    "similarity": result["similarity"],
                    "source": result.get("meta", {}).get("source", "unknown"),
                    "filename": result.get("meta", {}).get("filename", "unknown"),
                    "metadata": result.get("meta", {})
                })
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching: {e}")
            return []
    
    def answer_question(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Answer a question using retrieved context.
        
        Args:
            question: User question
            top_k: Number of context chunks to retrieve
            
        Returns:
            Dictionary with answer and sources
        """
        try:
            # Retrieve relevant context
            results = self.search(question, top_k=top_k)
            
            if not results:
                return {
                    "answer": "I couldn't find any relevant information to answer your question.",
                    "sources": [],
                    "confidence": 0.0
                }
            
            # Combine context
            context_texts = [r["text"] for r in results]
            combined_context = "\n\n".join(context_texts)
            
            # Generate answer (simple extractive approach)
            # For production, integrate with LLM like GPT
            answer = self._generate_answer_simple(question, combined_context, results)
            
            return {
                "answer": answer,
                "sources": results,
                "confidence": results[0]["similarity"] if results else 0.0
            }
            
        except Exception as e:
            logger.error(f"Error answering question: {e}")
            return {
                "answer": f"Error: {str(e)}",
                "sources": [],
                "confidence": 0.0
            }
    
    def _generate_answer_simple(self, question: str, context: str, results: List[Dict]) -> str:
        """
        Generate a simple answer from context.
        For production, replace with LLM integration.
        """
        # Simple extractive answer: return most relevant passage
        if results:
            top_result = results[0]
            answer = (
                f"Based on the most relevant document (similarity: {top_result['similarity']:.2f}):\n\n"
                f"{top_result['text'][:500]}..."
            )
            return answer
        return "No relevant information found."
    
    def _generate_chunk_id(self, source: str, index: int) -> str:
        """Generate unique chunk ID."""
        content = f"{source}_{index}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the index."""
        try:
            return self.endee_client.describe_index()
        except Exception as e:
            logger.error(f"Error getting index stats: {e}")
            return {}
