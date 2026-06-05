import logging
from typing import Any, Dict

from langgraph.checkpoint.memory import MemorySaver

from .decisions import DecisionPolicy
from .nodes import (
    ChatNode,
    FallbackNode,
    GenerateNode,
    MathSolverNode,
    PreRetrieveNode,
    QueryRewriterNode,
    ReflectiveGraderNode,
    RetrieveNode,
    RouterNode,
)
from .services.generation_service import GenerationService
from .services.grading_service import GradingService
from .services.math_solver_service import MathSolverService
from .services.retrieval_service import RetrievalService
from .services.rewrite_service import RewriteService
from .services.routing_service import RoutingService
from .state import create_initial_state
from .workflow import build_agent_workflow
from src.utils.config_loader import load_config


class AgentGraph:
    """Agent graph facade.

    The graph structure lives in workflow.py, conditional edges live in
    decisions.py, and every graph node lives under agent/nodes.
    """

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()

        self.config = config
        agent_config = config.get("agent", {})

        self.max_loop_count = agent_config.get("max_loop_count", 2)
        self.self_refine_max = agent_config.get("self_refine_max", 2)
        self.early_stop_threshold = agent_config.get("early_stop_threshold", 5)
        self.fallback_message = agent_config.get(
            "fallback_message",
            "在教材中未找到准确定义，建议换个问法",
        )
        self.pre_retrieve_threshold = agent_config.get("pre_retrieve_threshold", 0.9)

        self.retrieval_service = RetrievalService(
            config.get("retriever", {}),
            pre_retrieve_threshold=self.pre_retrieve_threshold,
        )
        self.generation_service = GenerationService(
            config.get("generator", {}),
            fallback_message=self.fallback_message,
        )
        self.routing_service = RoutingService(config)
        self.rewrite_service = RewriteService(config)
        self.math_solver_service = MathSolverService(config)
        self.grading_service = GradingService(config)

        self.nodes = self._create_nodes()
        self.decisions = DecisionPolicy(
            max_loop_count=self.max_loop_count,
            self_refine_max=self.self_refine_max,
            pass_threshold=self.grading_service.pass_threshold,
            rag_threshold=self.grading_service.rag_threshold,
        )

        self.graph = build_agent_workflow(self.nodes, self.decisions)
        self.checkpointer = MemorySaver()
        self.compiled_graph = self.graph.compile(checkpointer=self.checkpointer)

        logging.info(
            "AgentGraph initialized: max_loop_count=%s, self_refine_max=%s, "
            "relevance_threshold=%s",
            self.max_loop_count,
            self.self_refine_max,
            self.retrieval_service.relevance_threshold,
        )

    def _create_nodes(self) -> dict:
        return {
            "router": RouterNode(self.routing_service),
            "pre_retrieve": PreRetrieveNode(self.retrieval_service),
            "math_solver": MathSolverNode(self.math_solver_service),
            "reflective_grader": ReflectiveGraderNode(self.grading_service),
            "rewriter": QueryRewriterNode(self.rewrite_service),
            "retrieve": RetrieveNode(self.retrieval_service),
            "generate": GenerateNode(self.generation_service),
            "chat": ChatNode(self.generation_service),
            "fallback": FallbackNode(self.generation_service),
        }

    def run(self, question: str, config: dict = None) -> Dict[str, Any]:
        logging.info(f"Agent v2.2 starts: {question}")

        initial_state = create_initial_state(question)

        try:
            final_state = self.compiled_graph.invoke(
                initial_state,
                config={"configurable": {"thread_id": "math_agent"}},
            )

            result = {
                "question": question,
                "answer": final_state.get("answer", ""),
                "route": final_state.get("route", "Unknown"),
                "loop_count": final_state.get("loop_count", 0),
                "self_refine_count": final_state.get("self_refine_count", 0),
                "score": final_state.get("score", 0),
                "critique": final_state.get("critique", ""),
                "generation_source": final_state.get("generation_source", "unknown"),
                "documents": final_state.get("documents", []),
                "documents_retrieved": len(final_state.get("documents", [])),
                "is_relevant": final_state.get("is_relevant", False),
                "logic_path": final_state.get("logic_path", ""),
                "error": final_state.get("error", ""),
            }

            logging.info(
                "Agent finished: logic_path=%s, source=%s",
                result["logic_path"],
                result["generation_source"],
            )
            return result

        except Exception as exc:
            logging.error(f"Agent run failed: {exc}")
            import traceback

            traceback.print_exc()
            return {
                "question": question,
                "answer": f"Agent 系统错误: {str(exc)}",
                "route": "Error",
                "loop_count": 0,
                "self_refine_count": 0,
                "score": 0,
                "critique": "",
                "generation_source": "error",
                "documents_retrieved": 0,
                "is_relevant": False,
                "error": str(exc),
            }


def create_agent(config: dict = None) -> AgentGraph:
    return AgentGraph(config)
