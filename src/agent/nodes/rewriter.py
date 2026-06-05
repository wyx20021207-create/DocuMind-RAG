from typing import Any, Dict

from src.agent.services.rewrite_service import RewriteService


class QueryRewriterNode:
    def __init__(self, rewrite_service=None):
        self.rewrite_service = (
            rewrite_service
            if hasattr(rewrite_service, "rewrite_state")
            else RewriteService(rewrite_service)
        )

    def __call__(self, state: dict) -> Dict[str, Any]:
        return self.rewrite_service.rewrite_state(state)
