🤖 **Intelligent Document Q&A System**

A high-performance Retrieval-Augmented Generation (RAG) system designed to provide accurate, context-aware answers from custom document datasets. This project leverages the **Endee Vector Database** for efficient semantic search and **Sentence Transformers** for high-quality embedding generation.


🏗️ **System Architecture**

The system follows a streamlined RAG pipeline that bridges document ingestion with real-time semantic retrieval.

- Document Processor: Loads and chunks documents (PDF, TXT, DOCX, MD) into semantic units.

- Embedding Generator: Converts text into 384-dimensional vectors using all-MiniLM-L6-v2.

- Endee Vector Database: Stores embeddings and performs lightning-fast HNSW-based similarity searches.

- RAG Orchestrator: Combines retrieved context with user queries to generate grounded responses.


🚀 **Quick Start**

1. Start Endee Vector Database

docker run -d -p 8080:8080 -v endee-data:/data --name endee-server endeeio/endee-server:latest

2. Setup

git clone https://github.com/Anisca-hub/Document-QA-System-RAG

cd intelligent-doc-qa

python -m venv venv

source venv/bin/activate  

pip install -r requirements.txt

3. Initialize & Ingest

python cli.py init

python cli.py ingest --directory ./data/documents

4. Query

CLI Mode: python cli.py interactive

Web UI: streamlit run app.py


🌟 **Key Features**

- Semantic Intelligence: Moves beyond keyword matching to meaning-based retrieval.

- Production-Ready Stack: Modular design with centralized configuration (settings.py), logging, and error handling.

- Dual-Interface: Full-featured CLI for automation and a sleek Streamlit web interface for users.

- Scalable Architecture: Built to handle thousands of documents with metadata filtering and configurable precision.

- Comprehensive Testing: Includes a full pytest suite for system reliability.


📊 **Technical Specifications**

![alt text](image.png)


⚙️ **Detailed Endee Configuration & Troubleshooting** 

For advanced users and deployment tuning:

- Authentication: Run with -e NDD_AUTH_TOKEN=your_token to secure the instance.

- Build from Source: Supported for Linux (AVX2/AVX512) and macOS (NEON/Apple Silicon) via the install.sh and run.sh scripts in the Endee repository.

- Performance Tuning: Adjust NDD_NUM_THREADS in Docker environment variables to match your host hardware.

- Troubleshooting: If port 8080 is blocked, map to a different host port (e.g., -p 8081:8080) and update your .env file accordingly.


🧪 **Testing**

Ensure code integrity and system performance:

pytest tests/ -v --cov=src


🔮 **Future Roadmap**

[ ] LLM Integration: Seamless switching between OpenAI, Anthropic, or local Ollama models.

[ ] Hybrid Search: Combining keyword and semantic search for precision.

[ ] Advanced Analytics: Monitoring retrieval quality with RAGAS.

[ ] Multi-Tenancy: Secure document access control.
