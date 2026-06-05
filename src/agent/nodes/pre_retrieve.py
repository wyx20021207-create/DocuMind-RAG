from typing import Any, Dict


class PreRetrieveNode:
    def __init__(self, retrieval_service):
        self.retrieval_service = retrieval_service

    def __call__(self, state: dict) -> Dict[str, Any]:
        return self.retrieval_service.pre_retrieve(state)
