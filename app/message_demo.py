from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


def assistant_node(state: ChatState) -> dict:
    latest_message = state["messages"][-1]
    return {
        "messages": [
            AIMessage(content=f"You said: {latest_message.content}")
        ]
    }


builder = StateGraph(ChatState)
builder.add_node("assistant", assistant_node)
builder.add_edge(START, "assistant")
builder.add_edge("assistant", END)
graph = builder.compile()


def main() -> None:
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="Hello, I need support.")]
        }
    )

    for message in result["messages"]:
        print(type(message).__name__, ":", message.content)


if __name__ == "__main__":
    main()
