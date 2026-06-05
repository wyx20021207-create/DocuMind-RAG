from typing import Any, Dict

from src.agent.services.math_solver_service import MathSolverService


class MathSolverNode:
    def __init__(self, math_solver_service=None):
        self.math_solver_service = (
            math_solver_service
            if hasattr(math_solver_service, "solve_state")
            else MathSolverService(math_solver_service)
        )

    def __call__(self, state: dict) -> Dict[str, Any]:
        return self.math_solver_service.solve_state(state)
