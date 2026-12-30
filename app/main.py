import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
groq_model = os.getenv("GROQ_MODEL")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")
if not groq_model:
    raise ValueError("GROQ_MODEL is missing from .env")

# 1. Configure the Groq model
llm = ChatGroq(
    model=groq_model,
    api_key=groq_api_key,
    temperature=0.3,
)


# 2. Define the chatbot node
def chatbot(state: MessagesState):
    system_message = SystemMessage(
        content=(
            "You are a helpful AI assistant. "
            "Answer clearly and use the previous conversation when relevant."
        )
    )

    # Send the system instruction plus the conversation history to Groq.
    response = llm.invoke([system_message, *state["messages"]])

    # MessagesState's reducer appends this AI response to the history.
    return {"messages": [response]}


# 3. Build the graph
builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# 4. Add a checkpointer
memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)


# 5. Start the interactive terminal chat
def run_chat():
    # Keep one ID for the entire conversation.
    thread_id = "terminal-chat-session-1"

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    print("\nLangGraph Chatbot is ready!")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        user_text = input("You: ").strip()

        if not user_text:
            print("Please enter a message.\n")
            continue

        if user_text.lower() in {"exit", "quit"}:
            print("Chat ended.")
            break

        # Send only the new message. The checkpointer restores earlier state.
        result = graph.invoke(
            {"messages": [HumanMessage(content=user_text)]},
            config=config,
        )

        assistant_message = result["messages"][-1]
        print(f"\nAssistant: {assistant_message.content}\n")


def main() -> None:
    run_chat()


if __name__ == "__main__":
    run_chat()
