import logging
from typing import Literal

from .state import AgentState


class DecisionPolicy:
    """Conditional edge decisions for the agent workflow."""

    def __init__(
        self,
        max_loop_count: int,
        self_refine_max: int,
        pass_threshold: int,
        rag_threshold: int,
    ):
        self.max_loop_count = max_loop_count
        self.self_refine_max = self_refine_max
        self.pass_threshold = pass_threshold
        self.rag_threshold = rag_threshold

    def route(self, state: AgentState) -> Literal["Chat", "Math", "Fallback"]:
        loop_count = state.get("loop_count", 0)

        if loop_count >= self.max_loop_count:
            logging.warning(
                f"Max loop count reached ({loop_count}); routing to Fallback"
            )
            return "Fallback"

        return state.get("route", "Math")

    def after_pre_retrieve(
        self, state: AgentState
    ) -> Literal["generate", "math_solver"]:
        return (
            "generate"
            if state.get("pre_retrieve_decision", "agent") == "direct_rag"
            else "math_solver"
        )

    def after_reflective_grader(
        self, state: AgentState
    ) -> Literal["fast_track", "self_refine", "rag"]:
        score = state.get("score", 0)
        self_refine_count = state.get("self_refine_count", 0)

        logging.info(
            f"Reflective decision: score={score}, "
            f"self_refine_count={self_refine_count}"
        )

        if score >= self.pass_threshold:
            logging.info("Fast-track: draft passed reflective grading")
            return "fast_track"

        if score >= self.rag_threshold:
            if self_refine_count >= self.self_refine_max:
                logging.info(
                    f"Self-refine limit reached ({self_refine_count}); routing to RAG"
                )
                return "rag"
            logging.info(f"Self-refine track: round {self_refine_count + 1}")
            return "self_refine"

        logging.info(f"RAG track: score={score} < threshold")
        return "rag"

    def after_retrieve(
        self, state: AgentState
    ) -> Literal["generate", "rewriter", "fallback"]:
        is_relevant = state.get("is_relevant", False)
        loop_count = state.get("loop_count", 0)

        if is_relevant:
            return "generate"

        if loop_count >= self.max_loop_count:
            logging.warning(
                f"Retrieval irrelevant and max loop reached ({loop_count}); "
                "routing to Fallback"
            )
            return "fallback"

        logging.info(f"Retrieval irrelevant (loop={loop_count}); retry rewrite")
        return "rewriter"
