from typing import Any, Dict

from src.agent.services.grading_service import GradingService


class ReflectiveGraderNode:
    def __init__(self, grading_service=None):
        self.grading_service = (
            grading_service
            if hasattr(grading_service, "grade_state")
            else GradingService(grading_service)
        )

    def __call__(self, state: dict) -> Dict[str, Any]:
        return self.grading_service.grade_state(state)
