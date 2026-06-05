from langgraph.graph import END, StateGraph

from .state import AgentState


def build_agent_workflow(nodes: dict, decisions) -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("router", nodes["router"])
    workflow.add_node("pre_retrieve", nodes["pre_retrieve"])
    workflow.add_node("math_solver", nodes["math_solver"])
    workflow.add_node("reflective_grader", nodes["reflective_grader"])
    workflow.add_node("rewriter", nodes["rewriter"])
    workflow.add_node("retrieve", nodes["retrieve"])
    workflow.add_node("generate", nodes["generate"])
    workflow.add_node("chat", nodes["chat"])
    workflow.add_node("fallback", nodes["fallback"])

    workflow.set_entry_point("router")

    workflow.add_conditional_edges(
        "router",
        decisions.route,
        {
            "Chat": "chat",
            "Math": "pre_retrieve",
            "Fallback": "fallback",
        },
    )

    workflow.add_conditional_edges(
        "pre_retrieve",
        decisions.after_pre_retrieve,
        {
            "generate": "generate",
            "math_solver": "math_solver",
        },
    )

    workflow.add_edge("math_solver", "reflective_grader")

    workflow.add_conditional_edges(
        "reflective_grader",
        decisions.after_reflective_grader,
        {
            "fast_track": "generate",
            "self_refine": "math_solver",
            "rag": "rewriter",
        },
    )

    workflow.add_edge("rewriter", "retrieve")

    workflow.add_conditional_edges(
        "retrieve",
        decisions.after_retrieve,
        {
            "generate": "generate",
            "rewriter": "rewriter",
            "fallback": "fallback",
        },
    )

    workflow.add_edge("generate", END)
    workflow.add_edge("chat", END)
    workflow.add_edge("fallback", END)

    return workflow
