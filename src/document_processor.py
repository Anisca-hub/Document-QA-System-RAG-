"""
Document Processor
Handles loading and chunking of various document formats.
"""

import os
import logging
from typing import List, Dict, Any
from pathlib import Path
import re

# PDF processing
try:
    from pypdf import PdfReader
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# DOCX processing
try:
    from docx import Document as DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

# Markdown processing
try:
    import markdown
    from bs4 import BeautifulSoup
    MARKDOWN_AVAILABLE = True
except ImportError:
    MARKDOWN_AVAILABLE = False

from config.settings import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Process and chunk documents for vector storage."""
    
    def __init__(self):
        """Initialize document processor."""
        self.config = config.document
        logger.info(f"Document processor initialized (chunk_size: {self.config.chunk_size}, overlap: {self.config.chunk_overlap})")
    
    def load_document(self, file_path: str) -> str:
        """
        Load document content from file.
        
        Args:
            file_path: Path to document file
            
        Returns:
            Document text content
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = file_path.suffix.lower()
        
        if extension == ".txt":
            return self._load_txt(file_path)
        elif extension == ".pdf":
            return self._load_pdf(file_path)
        elif extension == ".docx":
            return self._load_docx(file_path)
        elif extension == ".md":
            return self._load_markdown(file_path)
        else:
            raise ValueError(f"Unsupported file format: {extension}")
    
    def _load_txt(self, file_path: Path) -> str:
        """Load plain text file."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    
    def _load_pdf(self, file_path: Path) -> str:
        """Load PDF file."""
        if not PDF_AVAILABLE:
            raise ImportError("pypdf is not installed. Install with: pip install pypdf")
        
        reader = PdfReader(str(file_path))
        text = []
        for page in reader.pages:
            text.append(page.extract_text())
        return "\n\n".join(text)
    
    def _load_docx(self, file_path: Path) -> str:
        """Load DOCX file."""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx is not installed. Install with: pip install python-docx")
        
        doc = DocxDocument(str(file_path))
        return "\n\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    
    def _load_markdown(self, file_path: Path) -> str:
        """Load Markdown file."""
        if not MARKDOWN_AVAILABLE:
            raise ImportError("markdown and beautifulsoup4 are not installed")
        
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            md_text = f.read()
        
        # Convert to HTML then extract text
        html = markdown.markdown(md_text)
        soup = BeautifulSoup(html, 'html.parser')
        return soup.get_text()
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List of chunk dictionaries with text and metadata
        """
        # Clean text
        text = self._clean_text(text)
        
        chunks = []
        chunk_size = self.config.chunk_size
        overlap = self.config.chunk_overlap
        
        # Split by sentences for better semantic chunks
        sentences = self._split_into_sentences(text)
        
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            # If adding this sentence exceeds chunk size
            if current_length + sentence_length > chunk_size and current_chunk:
                # Save current chunk
                chunk_text = " ".join(current_chunk)
                chunks.append({
                    "text": chunk_text,
                    "metadata": metadata or {},
                    "char_count": len(chunk_text)
                })
                
                # Start new chunk with overlap
                overlap_text = " ".join(current_chunk[-3:])  # Keep last 3 sentences for context
                current_chunk = [overlap_text, sentence] if len(overlap_text) < overlap else [sentence]
                current_length = len(" ".join(current_chunk))
            else:
                current_chunk.append(sentence)
                current_length += sentence_length + 1  # +1 for space
        
        # Add final chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append({
                "text": chunk_text,
                "metadata": metadata or {},
                "char_count": len(chunk_text)
            })
        
        logger.info(f"Created {len(chunks)} chunks from text")
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\-\:\;]', '', text)
        return text.strip()
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitter
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def process_document(self, file_path: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Load and chunk a document.
        
        Args:
            file_path: Path to document
            metadata: Optional metadata
            
        Returns:
            List of text chunks with metadata
        """
        logger.info(f"Processing document: {file_path}")
        
        # Load document
        text = self.load_document(file_path)
        
        # Add file metadata
        file_metadata = {
            "source": str(file_path),
            "filename": Path(file_path).name,
            **(metadata or {})
        }
        
        # Chunk text
        chunks = self.chunk_text(text, file_metadata)
        
        logger.info(f"Processed document: {len(chunks)} chunks created")
        return chunks
    
    def process_directory(self, directory_path: str) -> List[Dict[str, Any]]:
        """
        Process all supported documents in a directory.
        
        Args:
            directory_path: Path to directory
            
        Returns:
            List of all chunks from all documents
        """
        directory = Path(directory_path)
        
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        all_chunks = []
        
        for file_path in directory.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.config.supported_formats:
                try:
                    chunks = self.process_document(str(file_path))
                    all_chunks.extend(chunks)
                except Exception as e:
                    logger.error(f"Error processing {file_path}: {e}")
        
        logger.info(f"Processed {len(all_chunks)} total chunks from directory")
        return all_chunks
