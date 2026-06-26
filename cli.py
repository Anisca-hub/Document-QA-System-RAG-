"""
Command Line Interface for Intelligent Document Q&A System
Provides commands for document ingestion and querying.
"""

import sys
import argparse
import logging
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag_system import RAGSystem

console = Console()
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Intelligent Document Q&A System - Powered by Endee Vector Database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Initialize the system
  python cli.py init
  
  # Ingest a single document
  python cli.py ingest --file ./data/documents/document.pdf
  
  # Ingest entire directory
  python cli.py ingest --directory ./data/documents
  
  # Ask a question
  python cli.py query "What is machine learning?"
  
  # Interactive mode
  python cli.py interactive
  
  # View index statistics
  python cli.py stats
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Init command
    init_parser = subparsers.add_parser('init', help='Initialize the vector database index')
    init_parser.add_argument('--force', action='store_true', help='Force recreate index')
    
    # Ingest command
    ingest_parser = subparsers.add_parser('ingest', help='Ingest documents')
    ingest_group = ingest_parser.add_mutually_exclusive_group(required=True)
    ingest_group.add_argument('--file', '-f', help='Path to single document')
    ingest_group.add_argument('--directory', '-d', help='Path to directory of documents')
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Ask a question')
    query_parser.add_argument('question', help='Your question')
    query_parser.add_argument('--top-k', '-k', type=int, default=5, help='Number of results (default: 5)')
    
    # Interactive command
    subparsers.add_parser('interactive', help='Start interactive Q&A session')
    
    # Stats command
    subparsers.add_parser('stats', help='Show index statistics')
    
    # List command
    subparsers.add_parser('list', help='List all indexes')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize RAG system
    try:
        rag = RAGSystem()
    except Exception as e:
        console.print(f"[red]Error initializing system: {e}[/red]")
        console.print("[yellow]Make sure Endee server is running![/yellow]")
        return
    
    # Execute commands
    if args.command == 'init':
        handle_init(rag, args.force)
    elif args.command == 'ingest':
        handle_ingest(rag, args)
    elif args.command == 'query':
        handle_query(rag, args.question, args.top_k)
    elif args.command == 'interactive':
        handle_interactive(rag)
    elif args.command == 'stats':
        handle_stats(rag)
    elif args.command == 'list':
        handle_list(rag)


def handle_init(rag: RAGSystem, force: bool):
    """Handle init command."""
    console.print("[cyan]Initializing vector database index...[/cyan]")
    
    if force:
        console.print("[yellow]Force mode: Will recreate index if exists[/yellow]")
    
    success = rag.initialize_index(force=force)
    
    if success:
        console.print("[green]✓ Index initialized successfully![/green]")
    else:
        console.print("[red]✗ Failed to initialize index[/red]")


def handle_ingest(rag: RAGSystem, args):
    """Handle ingest command."""
    if args.file:
        console.print(f"[cyan]Ingesting document: {args.file}[/cyan]")
        success = rag.ingest_document(args.file)
    else:
        console.print(f"[cyan]Ingesting documents from: {args.directory}[/cyan]")
        success = rag.ingest_directory(args.directory)
    
    if success:
        console.print("[green]✓ Ingestion completed successfully![/green]")
    else:
        console.print("[red]✗ Ingestion failed[/red]")


def handle_query(rag: RAGSystem, question: str, top_k: int):
    """Handle query command."""
    console.print(f"\n[cyan]Question:[/cyan] {question}\n")
    
    with console.status("[cyan]Searching for answer...[/cyan]"):
        result = rag.answer_question(question, top_k=top_k)
    
    # Display answer
    answer_panel = Panel(
        result["answer"],
        title="[green]Answer[/green]",
        border_style="green"
    )
    console.print(answer_panel)
    
    # Display sources
    if result["sources"]:
        console.print(f"\n[cyan]Sources (Top {len(result['sources'])}):[/cyan]")
        
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Rank", style="dim", width=6)
        table.add_column("Similarity", justify="right", width=10)
        table.add_column("Source", width=40)
        table.add_column("Preview", width=60)
        
        for i, source in enumerate(result["sources"], 1):
            preview = source["text"][:100] + "..." if len(source["text"]) > 100 else source["text"]
            table.add_row(
                str(i),
                f"{source['similarity']:.4f}",
                source["filename"],
                preview
            )
        
        console.print(table)


def handle_interactive(rag: RAGSystem):
    """Handle interactive mode."""
    console.print(Panel(
        "[bold cyan]Intelligent Document Q&A System[/bold cyan]\n"
        "Ask questions about your documents!\n"
        "Type 'exit' or 'quit' to end the session.",
        border_style="cyan"
    ))
    
    while True:
        try:
            question = console.input("\n[yellow]Your question:[/yellow] ").strip()
            
            if question.lower() in ['exit', 'quit', 'q']:
                console.print("[cyan]Goodbye![/cyan]")
                break
            
            if not question:
                continue
            
            handle_query(rag, question, top_k=5)
            
        except KeyboardInterrupt:
            console.print("\n[cyan]Goodbye![/cyan]")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


def handle_stats(rag: RAGSystem):
    """Handle stats command."""
    console.print("[cyan]Fetching index statistics...[/cyan]")
    
    stats = rag.get_index_stats()
    
    if stats:
        table = Table(title="Index Statistics", show_header=True, header_style="bold magenta")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        
        for key, value in stats.items():
            table.add_row(str(key), str(value))
        
        console.print(table)
    else:
        console.print("[yellow]No statistics available[/yellow]")


def handle_list(rag: RAGSystem):
    """Handle list command."""
    console.print("[cyan]Listing all indexes...[/cyan]")
    
    indexes = rag.endee_client.list_indexes()
    
    if indexes:
        table = Table(title="Available Indexes", show_header=True, header_style="bold magenta")
        table.add_column("Name", style="cyan")
        table.add_column("Dimension", justify="right")
        table.add_column("Space Type")
        table.add_column("Precision")
        
        for idx in indexes:
            table.add_row(
                idx.get("name", "N/A"),
                str(idx.get("dimension", "N/A")),
                idx.get("space_type", "N/A"),
                idx.get("precision", "N/A")
            )
        
        console.print(table)
    else:
        console.print("[yellow]No indexes found[/yellow]")


if __name__ == "__main__":
    main()
