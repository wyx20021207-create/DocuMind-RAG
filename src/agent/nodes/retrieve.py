from typing import Any, Dict


class RetrieveNode:
    def __init__(self, retrieval_service):
        self.retrieval_service = retrieval_service

    def __call__(self, state: dict) -> Dict[str, Any]:
        return self.retrieval_service.retrieve(state)
