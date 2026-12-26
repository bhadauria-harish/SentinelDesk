from typing import Annotated, Any

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    plan_id: str | None
    plan_goal: str | None
    plan: list[dict[str, Any]]
    current_step_idx: int
    step_results: list[str]
    replan_count: int
    active_specialist: str
    route_reason: str
    tool_rounds: int