"""
Streamlit Web Interface for Intelligent Document Q&A System
Beautiful and interactive UI for document querying.
"""

import sys
import streamlit as st
from pathlib import Path
import time

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from src.rag_system import RAGSystem

# Page configuration
st.set_page_config(
    page_title="Intelligent Document Q&A",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .stAlert {
        padding: 1rem;
        margin: 1rem 0;
    }
    .source-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_rag():
    """Initialize RAG system (cached)."""
    return RAGSystem()


def main():
    """Main application."""
    
    # Header
    st.markdown('<h1 class="main-header">🤖 Intelligent Document Q&A System</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Initialize RAG system
    try:
        rag = initialize_rag()
    except Exception as e:
        st.error(f"❌ Error initializing system: {e}")
        st.warning("⚠️ Make sure Endee server is running!")
        st.code("docker run -p 8080:8080 -v endee-data:/data --name endee-server endeeio/endee-server:latest")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Index management
        st.subheader("📊 Index Management")
        if st.button("Initialize Index", use_container_width=True):
            with st.spinner("Initializing index..."):
                success = rag.initialize_index()
                if success:
                    st.success("✅ Index initialized!")
                else:
                    st.error("❌ Failed to initialize index")
        
        if st.button("View Index Stats", use_container_width=True):
            stats = rag.get_index_stats()
            if stats:
                st.json(stats)
            else:
                st.info("No statistics available")
        
        st.markdown("---")
        
        # Document ingestion
        st.subheader("📁 Document Ingestion")
        
        uploaded_file = st.file_uploader(
            "Upload a document",
            type=['txt', 'pdf', 'docx', 'md'],
            help="Supported formats: TXT, PDF, DOCX, Markdown"
        )
        
        if uploaded_file is not None:
            # Save uploaded file temporarily
            temp_path = Path("temp") / uploaded_file.name
            temp_path.parent.mkdir(exist_ok=True)
            
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            if st.button("Ingest Document", use_container_width=True):
                with st.spinner(f"Ingesting {uploaded_file.name}..."):
                    success = rag.ingest_document(str(temp_path))
                    
                if success:
                    st.success(f"✅ Successfully ingested {uploaded_file.name}!")
                else:
                    st.error("❌ Failed to ingest document")
        
        st.markdown("---")
        
        # Search settings
        st.subheader("🔍 Search Settings")
        top_k = st.slider("Number of results", min_value=1, max_value=10, value=5)
        
        st.markdown("---")
        st.info("💡 **Tip:** Upload your documents first, then ask questions!")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("💬 Ask Questions")
        
        # Initialize selected question in session state if not exists
        if 'selected_question' not in st.session_state:
            st.session_state.selected_question = ""
        
        # Question input - use the selected question as default value
        question = st.text_input(
            "Your question:",
            value=st.session_state.selected_question,
            placeholder="What is the main topic of the documents?",
            key="question_input"
        )
        
        col_search, col_clear = st.columns([1, 1])
        
        with col_search:
            search_button = st.button("🔍 Search", use_container_width=True, type="primary")
        
        with col_clear:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.selected_question = ""
                st.rerun()
        
        # Process query
        if search_button and question:
            with st.spinner("🔍 Searching for answer..."):
                start_time = time.time()
                result = rag.answer_question(question, top_k=top_k)
                end_time = time.time()
            
            # Display answer
            st.markdown("### 📝 Answer")
            st.success(result["answer"])
            
            st.caption(f"⏱️ Search time: {end_time - start_time:.2f}s | Confidence: {result['confidence']:.2%}")
            
            # Display sources
            if result["sources"]:
                st.markdown("### 📚 Sources")
                
                for i, source in enumerate(result["sources"], 1):
                    with st.expander(f"📄 Source {i} - {source['filename']} (Similarity: {source['similarity']:.4f})"):
                        st.markdown(f"**Text:**")
                        st.write(source["text"])
                        
                        st.markdown(f"**Metadata:**")
                        st.json(source["metadata"])
        
        elif search_button and not question:
            st.warning("⚠️ Please enter a question!")
    
    with col2:
        st.header("📊 Quick Stats")
        
        # Get index stats
        stats = rag.get_index_stats()
        
        if stats:
            # Display key metrics
            metric_col1, metric_col2 = st.columns(2)
            
            with metric_col1:
                st.metric(
                    "Index Name",
                    stats.get("name", "N/A")
                )
                st.metric(
                    "Dimension",
                    stats.get("dimension", "N/A")
                )
            
            with metric_col2:
                st.metric(
                    "Space Type",
                    stats.get("space_type", "N/A")
                )
                st.metric(
                    "Precision",
                    stats.get("precision", "N/A")
                )
        else:
            st.info("Initialize index to see statistics")
        
        st.markdown("---")
        
        # Example questions
        st.header("💡 Example Questions")
        example_questions = [
            "What is the main topic?",
            "Summarize the key points",
            "Who are the authors mentioned?",
            "What are the conclusions?",
            "Explain the methodology"
        ]
        
        for eq in example_questions:
            if st.button(eq, use_container_width=True, key=f"example_{eq}"):
                st.session_state.selected_question = eq
                st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            Powered by <a href='https://github.com/EndeeLabs/endee' target='_blank'>Endee Vector Database</a> | 
            Built with ❤️ using Streamlit
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
