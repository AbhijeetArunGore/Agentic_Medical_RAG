"""Main entry point for Agentic Medical RAG application.

Supports running in CLI mode, starting the FastAPI server, setting up vector store, or ingesting files.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import argparse
import uuid

import uvicorn

from app.agents.orchestrator import create_medical_graph
from app.rag.ingestion import DocumentIngestor
from app.rag.vector_store import VectorStoreManager
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger("Main")


def setup_knowledge_base(force_reseed: bool = False):
    """Seed vector database with clinical guidelines."""
    logger.info(f"Initializing vector store knowledge base (force_reseed={force_reseed})...")
    vm = VectorStoreManager(force_reseed=force_reseed)
    count = vm.seed_initial_knowledge_base(force_reseed=force_reseed)
    logger.info(f"Knowledge base seeded with {count} guidelines.")


def run_cli_pipeline(patient_id: str = "PAT-2026-X88", query: str | None = None):
    """Executes stateful multi-agent LangGraph workflow via CLI.

    Args:
        patient_id (str): Patient ID identifier.
        query (str): Clinical evaluation query.
    """
    print("\n" + "=" * 80)
    print("=== STARTING AGENTIC MEDICAL RAG (LangGraph Multi-Agent Pipeline) ===")
    print("=" * 80 + "\n")

    app = create_medical_graph()

    initial_state = {
        "patient_id": patient_id,
        "patient_history": "",
        "clinical_trends": [],
        "query": query or "Treatment for rising creatinine and high HbA1c",
        "retrieved_docs": [],
        "retrieved_chunks": [],
        "draft_briefing": "",
        "reasoning": "Starting diagnostic flow.",
        "verified": False,
        "abstained": False,
        "abstention_reason": None,
        "contradictions": [],
        "safety_flags": [],
        "final_report": "",
        "citations": [],
        "validated_citations": [],
        "iteration_count": 0,
        "max_iterations": settings.MAX_AGENT_ITERATIONS,
    }

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    for event in app.stream(initial_state, config):
        for node_name, state_update in event.items():
            print(f"\n[NODE COMPLETED: {node_name.upper()}]")
            if "reasoning" in state_update:
                print(f"Agent Reasoning Trace: {state_update['reasoning']}")

    final_state = app.get_state(config).values

    print("\n" + "=" * 80)
    if final_state.get("final_report"):
        print("=== FINAL GENERATED BRIEFING ===")
        print(final_state["final_report"])
    else:
        print("=== PIPELINE TERMINATED: Safety Halt Flagged ===")
        print(f"Safety Warnings: {final_state.get('contradictions')}")
    print("=" * 80 + "\n")


def ingest_file(file_path: str):
    """Ingest a clinical text, markdown, json, or pdf document from CLI."""
    p = Path(file_path)
    if not p.exists():
        print(f"Error: file not found: {file_path}")
        sys.exit(1)

    ingestor = DocumentIngestor()
    summary, chunks = ingestor.process_file(p)
    if chunks:
        vm = VectorStoreManager()
        vm.add_chunks(chunks)
        print(f"Successfully ingested {len(chunks)} chunks into ChromaDB from {p.name}")
    else:
        print(f"Ingestion result: {summary.status}")


def start_server():
    """Starts FastAPI REST server with Uvicorn."""
    print("\n🚀 FastAPI Web Server running!")
    print(f"👉 Access in browser: http://localhost:{settings.API_PORT}/")
    print(f"📚 Interactive Swagger API Docs: http://localhost:{settings.API_PORT}/docs\n")
    logger.info(f"Binding host {settings.API_HOST}:{settings.API_PORT}")
    uvicorn.run(
        "app.api.routes:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=False,
    )


def main():
    """Main execution router handling CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Agentic Medical RAG - Clinical Decision Support System"
    )
    parser.add_argument("--server", action="store_true", help="Start FastAPI REST server")
    parser.add_argument(
        "--setup-db", action="store_true", help="Initialize and seed ChromaDB vector store"
    )
    parser.add_argument(
        "--reseed",
        action="store_true",
        help="Force delete and recreate ChromaDB collection when used with --setup-db",
    )
    parser.add_argument(
        "--ingest", type=str, default=None, help="Path to document (pdf, txt, md, json) to ingest"
    )
    parser.add_argument(
        "--patient-id", type=str, default="PAT-2026-X88", help="Patient ID for CLI run"
    )
    parser.add_argument("--query", type=str, default=None, help="Custom query for CLI run")

    args = parser.parse_args()

    if args.setup_db:
        setup_knowledge_base(force_reseed=args.reseed)
    elif args.ingest:
        ingest_file(args.ingest)
    elif args.server:
        start_server()
    else:
        run_cli_pipeline(patient_id=args.patient_id, query=args.query)


if __name__ == "__main__":
    main()
