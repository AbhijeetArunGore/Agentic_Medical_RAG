"""LangGraph stateful workflow orchestrator for Medical AI agents.

Architectural Mechanics:
- Strongly Typed AgentState: Coordinates clinical data across all specialized agents.
- Maximum Iteration Safeguard: Enforces max_iterations boundary to strictly prevent graph loops.
- Safety Routing Logic: Skeptic evaluates proposed treatment plans. Whether verified or flagged
  for contraindication/abstention, Scribe formats an authoritative, citation-grounded response.
- In-Memory Checkpointing: MemorySaver provides thread-isolated state inspection and debugging.
"""

from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from app.agents.historian import HistorianAgent
from app.agents.researcher import ResearcherAgent
from app.agents.scribe import ScribeAgent
from app.agents.skeptic import SkepticAgent
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger("Orchestrator")


class AgentState(TypedDict):
    """TypedDict defining state structure passed between agent nodes across graph executions."""

    patient_id: str
    patient_history: str
    clinical_trends: list[str]
    query: str
    retrieved_docs: list[str]
    retrieved_chunks: list[dict[str, Any]]
    draft_briefing: str
    reasoning: str
    verified: bool
    abstained: bool
    abstention_reason: str | None
    contradictions: list[str]
    safety_flags: list[str]
    final_report: str
    citations: list[str]
    validated_citations: list[dict[str, Any]]
    evidence_validation: dict[str, Any] | None
    llm_metrics: dict[str, Any] | None
    iteration_count: int
    max_iterations: int


def create_medical_graph(
    retriever: Any | None = None,
    max_iterations: int = settings.MAX_AGENT_ITERATIONS,
):
    """Build and compile the multi-agent state graph with clinical guardrails.

    Execution Flow:
    Entry -> Historian -> Researcher -> Skeptic -> Scribe -> END.
    """
    logger.info("Initializing Agentic Medical RAG LangGraph state machine...")

    # Step 1: Instantiate specialized agent node processors
    historian = HistorianAgent()
    researcher = ResearcherAgent(retriever=retriever)
    skeptic = SkepticAgent()
    scribe = ScribeAgent()

    # Step 2: Initialize StateGraph with the AgentState schema
    workflow = StateGraph(AgentState)

    # Step 3: Register graph nodes corresponding to agent process methods
    workflow.add_node("historian", historian.process)
    workflow.add_node("researcher", researcher.process)
    workflow.add_node("skeptic", skeptic.process)
    workflow.add_node("scribe", scribe.process)

    # Step 4: Define direct execution edges (Historian -> Researcher -> Skeptic)
    workflow.set_entry_point("historian")
    workflow.add_edge("historian", "researcher")
    workflow.add_edge("researcher", "skeptic")

    # Step 5: Implement iteration-guarded routing from Skeptic to Scribe
    def check_iteration_and_safety(state: dict[str, Any]) -> str:
        iter_count = state.get("iteration_count", 0)
        max_iters = state.get("max_iterations", max_iterations)

        # Allow full multi-agent pass (4 nodes) before halting
        if iter_count > (max_iters * 4):
            logger.warning(
                f"Maximum graph step limit ({max_iters * 4}) exceeded. Routing to terminal END."
            )
            return END

        # Route to Scribe for report synthesis (either verified briefing or structured safety notice)
        return "scribe"

    workflow.add_conditional_edges(
        "skeptic",
        check_iteration_and_safety,
        {"scribe": "scribe", END: END},
    )

    # Step 6: Connect Scribe node to terminal END node
    workflow.add_edge("scribe", END)

    # Step 7: Compile workflow graph with in-memory checkpointer
    memory = MemorySaver()
    compiled_app = workflow.compile(checkpointer=memory)
    logger.info("LangGraph state machine workflow compiled successfully.")
    return compiled_app
