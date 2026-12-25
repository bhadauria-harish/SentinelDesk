from typing import Annotated, Any
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    plan_id: str | None
    plan_goal: str | None
    plan: list[dict[str, Any]]
    current_step_idx: int
    step_results: list[str]
    replan_count: int