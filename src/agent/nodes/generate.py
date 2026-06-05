from typing import Any, Dict


class GenerateNode:
    def __init__(self, generation_service):
        self.generation_service = generation_service

    def __call__(self, state: dict) -> Dict[str, Any]:
        return self.generation_service.generate(state)
