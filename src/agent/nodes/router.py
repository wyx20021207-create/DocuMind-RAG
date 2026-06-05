from typing import Any, Dict

from src.agent.services.routing_service import RoutingService


class RouterNode:
    def __init__(self, routing_service=None):
        self.routing_service = (
            routing_service
            if hasattr(routing_service, "route_state")
            else RoutingService(routing_service)
        )

    def __call__(self, state: dict) -> Dict[str, Any]:
        return self.routing_service.route_state(state)
