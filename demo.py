"""
Demo script to showcase the Intelligent Document Q&A System
This script demonstrates the key features and capabilities.
"""

import sys
from pathlib import Path
import time
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from src.rag_system import RAGSystem

console = Console()


def print_banner():
    """Display welcome banner."""
    banner = """
╔═══════════════════════════════════════════════════════════════╗
║                                                                 ║
║     🤖 Intelligent Document Q&A System Demo                   ║
║        Powered by Endee Vector Database                        ║
║                                                                 ║
╚═══════════════════════════════════════════════════════════════╝
    """
    console.print(banner, style="bold cyan")


def demo_initialization():
    """Demo: Initialize the system."""
    console.print("\n[bold yellow]Step 1: System Initialization[/bold yellow]")
    console.print("Connecting to Endee vector database and initializing components...\n")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Initializing RAG System...", total=None)
        rag = RAGSystem()
        progress.update(task, completed=True)
        
        task = progress.add_task("Creating vector index...", total=None)
        rag.initialize_index()
        progress.update(task, completed=True)
    
    console.print("✅ [green]System initialized successfully![/green]\n")
    return rag


def demo_ingestion(rag: RAGSystem):
    """Demo: Document ingestion."""
    console.print("[bold yellow]Step 2: Document Ingestion[/bold yellow]")
    console.print("Ingesting sample documents about AI, ML, and Vector Databases...\n")
    
    doc_dir = Path("data/documents")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Processing and ingesting documents...", total=None)
        success = rag.ingest_directory(str(doc_dir))
        progress.update(task, completed=True)
    
    if success:
        console.print("✅ [green]Documents ingested successfully![/green]\n")
    else:
        console.print("❌ [red]Failed to ingest documents[/red]\n")
        return False
    
    # Show index stats
    stats = rag.get_index_stats()
    if stats:
        table = Table(title="Index Statistics", show_header=True)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        
        for key, value in stats.items():
            table.add_row(str(key), str(value))
        
        console.print(table)
        console.print()
    
    return True


def demo_search(rag: RAGSystem):
    """Demo: Semantic search."""
    console.print("[bold yellow]Step 3: Semantic Search[/bold yellow]")
    console.print("Demonstrating semantic search capabilities...\n")
    
    queries = [
        "What is machine learning?",
        "How do vector databases work?",
        "Applications of artificial intelligence"
    ]
    
    for query in queries:
        console.print(f"[cyan]Query:[/cyan] {query}")
        
        start_time = time.time()
        results = rag.search(query, top_k=3)
        end_time = time.time()
        
        console.print(f"[dim]Search time: {end_time - start_time:.3f}s[/dim]\n")
        
        # Display top result
        if results:
            top_result = results[0]
            panel = Panel(
                f"[bold]Similarity:[/bold] {top_result['similarity']:.4f}\n\n"
                f"[bold]Source:[/bold] {top_result['filename']}\n\n"
                f"[bold]Preview:[/bold]\n{top_result['text'][:200]}...",
                title="Top Result",
                border_style="green"
            )
            console.print(panel)
        
        console.print()
        time.sleep(1)


def demo_qa(rag: RAGSystem):
    """Demo: Question Answering."""
    console.print("[bold yellow]Step 4: Intelligent Question Answering[/bold yellow]")
    console.print("Demonstrating RAG-based Q&A...\n")
    
    questions = [
        "What are the types of machine learning?",
        "Explain the HNSW algorithm",
        "What are the challenges in AI ethics?"
    ]
    
    for question in questions:
        console.print(f"[cyan]Question:[/cyan] {question}\n")
        
        start_time = time.time()
        result = rag.answer_question(question, top_k=5)
        end_time = time.time()
        
        # Display answer
        answer_panel = Panel(
            result["answer"],
            title="[green]Answer[/green]",
            border_style="green"
        )
        console.print(answer_panel)
        
        # Show confidence and timing
        console.print(
            f"[dim]Confidence: {result['confidence']:.2%} | "
            f"Response time: {end_time - start_time:.3f}s | "
            f"Sources: {len(result['sources'])}[/dim]\n"
        )
        
        time.sleep(1.5)


def demo_features():
    """Demo: Highlight key features."""
    console.print("[bold yellow]Key Features Demonstrated:[/bold yellow]\n")
    
    features = [
        ("📚", "Multi-format document support", "TXT, PDF, DOCX, Markdown"),
        ("🔍", "Semantic search", "Meaning-based, not keyword matching"),
        ("⚡", "High-performance", "Powered by Endee's optimized HNSW"),
        ("💬", "Intelligent Q&A", "Context-aware answer generation"),
        ("🎯", "Accurate retrieval", "High similarity scores and relevance"),
        ("🚀", "Fast response", "Sub-second query processing"),
    ]
    
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("", style="cyan", width=5)
    table.add_column("Feature", style="green", width=25)
    table.add_column("Description", width=40)
    
    for emoji, feature, description in features:
        table.add_row(emoji, feature, description)
    
    console.print(table)
    console.print()


def main():
    """Run the demo."""
    try:
        print_banner()
        
        console.print("[bold]This demo will showcase:[/bold]")
        console.print("  1. System initialization and setup")
        console.print("  2. Document ingestion and indexing")
        console.print("  3. Semantic search capabilities")
        console.print("  4. Intelligent question answering\n")
        
        input("Press Enter to start the demo...")
        console.print()
        
        # Initialize system
        rag = demo_initialization()
        time.sleep(1)
        
        # Ingest documents
        if not demo_ingestion(rag):
            console.print("[red]Demo aborted due to ingestion failure[/red]")
            return
        time.sleep(1)
        
        # Demonstrate search
        demo_search(rag)
        time.sleep(1)
        
        # Demonstrate Q&A
        demo_qa(rag)
        time.sleep(1)
        
        # Show features
        demo_features()
        
        # Conclusion
        console.print(Panel(
            "[bold green]Demo completed successfully![/bold green]\n\n"
            "Try it yourself:\n"
            "  • CLI: python cli.py interactive\n"
            "  • Web: streamlit run app.py\n\n"
            "Add your own documents and start querying!",
            title="🎉 Success",
            border_style="green"
        ))
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Demo interrupted by user[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Error during demo: {e}[/red]")
        console.print("[yellow]Make sure Endee server is running![/yellow]")
        console.print("Start Endee: docker run -d -p 8080:8080 endeeio/endee-server:latest")


if __name__ == "__main__":
    main()
