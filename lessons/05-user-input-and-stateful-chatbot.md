# Lesson 05 — User Input and Stateful Chatbot with LangGraph

## Goal

In this lesson, we will replace hardcoded messages with dynamic user input from the terminal. We will also add conversation history, so the chatbot can answer follow-up questions using earlier messages in the same session.

We continue using **Groq**.

By the end, you will learn:
- Read user input using Python's `input()`.
- Use LangGraph's `MessagesState` for chat history.
- Use a checkpointer to retain state between graph invocations.
- Use `thread_id` to identify a conversation.
- Run a continuous chatbot loop.

> The input field in this lesson is the terminal prompt. We will build a browser-based input field in a later UI lesson.

---

## 1. Architecture

```text
User types a message
        |
        v
Python input()
        |
        v
Send new HumanMessage to LangGraph
        |
        v
Load conversation state for thread_id
        |
        v
Chatbot node sends history to Groq
        |
        v
Groq returns an AIMessage
        |
        v
LangGraph saves updated messages
        |
        v
Print response and wait for next input
```

## 2. Install or verify dependencies with `uv`

From the project root (`langgraph/`), ensure all required packages are added and synced:

```bash
uv add langgraph langchain-groq langchain-core python-dotenv
```

If syncing an existing checkout with `pyproject.toml` and `uv.lock`, run:

```bash
uv sync
```

Your `.env` file should contain the Groq credentials you configured in the previous lesson:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model_id
```

Do not commit `.env` to Git.

## 3. Understand the concepts

### `input()`

Python's built-in `input()` function waits until the user types a value and presses Enter:

```python
user_text = input("You: ")
print("You entered:", user_text)
```

It returns a string. We will wrap that string in a `HumanMessage`.

### `MessagesState`

LangGraph's `MessagesState` provides a `messages` field with a message reducer. When a node returns new messages, the reducer adds them to the existing message history rather than replacing the whole list.

### Checkpointer and `thread_id`

A checkpointer saves graph state between separate calls to `graph.invoke()`.

- Same `thread_id`: continue the same conversation.
- Different `thread_id`: use a separate conversation.
- A `thread_id` alone does not save state. The graph must be compiled with a checkpointer.

We use `InMemorySaver` in this lesson. It stores data in the running Python process. When the program exits, this in-memory state is lost. We will cover durable persistence in a later lesson.

---

## 4. Build the chatbot

Create or update `app/main.py`:

```python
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
```

## 5. Run the application

From your project root (`langgraph/`):

```bash
uv run python -m app.main
```

Or via the root entry point (`main.py`):

```bash
uv run main.py
```

Try this conversation:

```text
LangGraph Chatbot is ready!
Type 'exit' or 'quit' to stop.

You: My name is Alex.
Assistant: Nice to meet you, Alex!

You: What is my name?
Assistant: Your name is Alex.

You: Explain LangGraph in simple words.
Assistant: LangGraph is a framework for building stateful, multi-step AI workflows...

You: exit
Chat ended.
```

The exact answers will vary. The important test is whether the follow-up question can use the earlier message.

## 6. What happens across invocations?

First invocation:

```python
graph.invoke(
    {"messages": [HumanMessage(content="My name is Alex.")]},
    config=config,
)
```

The graph processes the message and saves the resulting state for this thread.

Second invocation:

```python
graph.invoke(
    {"messages": [HumanMessage(content="What is my name?")]},
    config=config,
)
```

Because the same `thread_id` is used, the checkpointer restores the earlier state. The new human message is added to it, and the chatbot receives the full message history.

Conceptually, the list becomes:

```text
Human: My name is Alex.
AI: Nice to meet you, Alex!
Human: What is my name?
AI: Your name is Alex.
```

You pass only the new message on the second invocation. The checkpointer manages the earlier state.

## 7. Experiment with a different thread ID

Change:

```python
thread_id = "terminal-chat-session-1"
```

to:

```python
thread_id = "terminal-chat-session-2"
```

Ask, "What is my name?" The chatbot should not know the name from the other thread.

Change back to the first ID while the same Python process is still running, and its in-memory state will be available again. If you stop and restart the program, the state will be gone because `InMemorySaver` is not durable storage.

Remember the distinction:

- **Conversation history:** messages stored in graph state.
- **Thread ID:** identifies a conversation.
- **Checkpointer:** saves and restores graph state.
- **Durable persistence:** storage that survives application restarts.

## 8. Common mistakes

### Using a thread ID without a checkpointer

A thread ID alone does not preserve state. Compile with a checkpointer:

```python
graph = builder.compile(checkpointer=InMemorySaver())
```

### Creating a new thread ID for every message

If you create a new ID inside the loop, each message becomes a separate conversation. Create the ID once before the `while` loop.

### Replacing the message list

With `MessagesState`, return the new message:

```python
return {"messages": [response]}
```

The message reducer appends it to the existing history.

### Expecting in-memory state to survive a restart

`InMemorySaver` is intended for learning and development. Its data is lost when the process stops.

### Sending only the latest message to the model

The chatbot node should use `state["messages"]` so the model can refer to previous turns.

---

## 9. Practical exercises

### Exercise 1 — Add a welcome message

When the program starts, print a welcome message explaining what the chatbot can do.

### Exercise 2 — Add a turn counter

Display the turn number before each prompt:

```text
Turn 1
You:
```

### Exercise 3 — Support multiple conversations

Ask the user for a conversation ID at startup and use it as `thread_id`. Test two IDs and confirm their histories are isolated.

### Exercise 4 — Add a clear command

Add a `clear` command. One simple approach is to create a new thread ID for subsequent messages. Do not assume deleting a local Python variable deletes an already-saved checkpoint.

### Exercise 5 — Inspect graph state

After a message is processed, inspect the saved state:

```python
snapshot = graph.get_state(config)
print(snapshot.values["messages"])
```

Observe how human and AI messages accumulate.

---

## 10. Completion checklist

- [x] The application accepts messages through `input()`.
- [x] The chatbot runs until `exit` or `quit`.
- [x] Groq responds to each message.
- [x] The chatbot answers follow-up questions using conversation history.
- [x] The same `thread_id` continues the conversation while the process is running.
- [x] A different `thread_id` starts a separate conversation.
- [ ] You understand why `InMemorySaver` loses state after a restart.

---

## 11. Next lesson

**Lesson 06 — Durable Conversation Memory and Persistence**

We will move beyond in-memory state and learn how to preserve conversations across application restarts using persistent checkpoint storage. We will also discuss managing conversation IDs for multiple users.

## Official references

- LangGraph persistence: https://docs.langchain.com/oss/python/langgraph/persistence
- LangGraph graph API and messages: https://docs.langchain.com/oss/python/langgraph/graph-api
- LangChain Groq integration: https://python.langchain.com/docs/integrations/chat/groq/
