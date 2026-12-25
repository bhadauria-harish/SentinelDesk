from langchain_core.messages import HumanMessage
from langgraph.types import Command

from os_agent.brain.graph import build_graph
from os_agent.history.db import ActionHistoryDB
from os_agent.voice.state_machine import VoiceStateMachine


def main() -> None:
    db = ActionHistoryDB()
    db.recover_after_crash()

    graph = build_graph(history_db=db)
    thread_config = {"configurable": {"thread_id": "voice-session-main"}}

    def handle_voice_command(transcript: str) -> str:
        state = graph.get_state(thread_config)

        # If the graph is paused at an interrupt(), treat this utterance as the confirmation reply
        if state.next:
            result = graph.invoke(Command(resume=transcript), thread_config)
        else:
            result = graph.invoke(
                {"messages": [HumanMessage(content=transcript)]},
                thread_config,
            )

        # Check if the graph paused on a new protected action
        updated_state = graph.get_state(thread_config)
        if updated_state.next and updated_state.tasks and updated_state.tasks[0].interrupts:
            payload = updated_state.tasks[0].interrupts[0].value
            return str(payload.get("question", "Please confirm or cancel."))

        return str(result["messages"][-1].content)

    def is_awaiting_confirmation() -> bool:
        return bool(graph.get_state(thread_config).next)

    def clear_pending_interrupt() -> None:
        state = graph.get_state(thread_config)
        if state.next:
            graph.invoke(Command(resume="cancel"), thread_config)

    vm = VoiceStateMachine(
        on_command=handle_voice_command,
        on_session_end=clear_pending_interrupt,
        is_awaiting_confirmation=is_awaiting_confirmation,
    )
    vm.run_forever()


if __name__ == "__main__":
    main()