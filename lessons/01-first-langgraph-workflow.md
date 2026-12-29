# Lesson 01 — Build Your First LangGraph Workflow

> Project: Customer Support AI Agent  
> Stack: Python + LangGraph  
> Goal: Build and run a minimal stateful graph without an LLM.

## 1. What you will build

In this lesson, you will create a tiny workflow:

```text
START
  |
  v
greet_user
  |
  v
END
```

The graph receives a user's name, runs a Python function (a node), updates shared state, and returns the result.

We are intentionally **not** connecting an LLM yet. First, understand the LangGraph execution model. In Lesson 02, we will connect an LLM.

## 2. Prerequisites

- Python 3.10 or newer (this project uses Python 3.15 via `.python-version`)
- [`uv`](https://docs.astral.sh/uv/) installed
- A terminal (PowerShell, CMD, macOS Terminal, or Linux shell)
- Your Python project already created (e.g., via `uv init`)

## 3. Install LangGraph with `uv`

From your project root (`langgraph/`), first make sure `pyproject.toml` does **not** use `name = "langgraph"`. If the folder was initialized as `langgraph`, `uv` will reject `uv add langgraph` as a self-dependency. Rename it in `pyproject.toml`:

```toml
[project]
name = "langgraph-customer-support"
```

Then install `langgraph` using `uv` (this automatically creates/uses `.venv/`, updates `pyproject.toml`, and generates `uv.lock`):

```bash
uv add langgraph
```

If you are cloning or syncing an existing project that already has `pyproject.toml` and `uv.lock`, run:

```bash
uv sync
```

You do not need `requirements.txt` or manual `pip freeze`—`pyproject.toml` and `uv.lock` track your dependencies and exact locked versions.

## 4. Project structure

The integrated project structure in `langgraph/`:

```text
langgraph/
├── app/
│   ├── __init__.py
│   └── main.py
├── lessons/
│   └── 01-first-langgraph-workflow.md
├── .venv/
├── .gitignore
├── .python-version
├── main.py
├── pyproject.toml
├── uv.lock
└── README.md
```

`app/main.py` holds the Lesson 01 workflow, and `main.py` delegates to `app.main.main()` so both entry points work.

## 5. Understand the four core building blocks

| Building block | Meaning |
|---|---|
| State | Shared data available to graph nodes |
| Node | A Python function that reads state and returns state updates |
| Edge | Defines which node runs next |
| Compile | Validates/builds the graph into an executable workflow |

`START` is the graph's entry point. `END` marks completion.

A node should generally return only the state fields it wants to update, rather than modifying the input state directly.

## 6. Implement your first graph

Add this code to `app/main.py`:

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


# 1. Define the shared state schema.
class SupportState(TypedDict):
    customer_name: str
    message: str
    response: str


# 2. Define a node.
# A node receives the current state and returns updates.
def greet_customer(state: SupportState) -> dict:
    name = state["customer_name"]

    return {
        "response": f"Hello {name}! Welcome to Customer Support. How can I help you?"
    }


# 3. Create the graph builder using the state schema.
builder = StateGraph(SupportState)

# 4. Register the node.
builder.add_node("greet_customer", greet_customer)

# 5. Define the execution flow.
builder.add_edge(START, "greet_customer")
builder.add_edge("greet_customer", END)

# 6. Compile the builder into an executable graph.
graph = builder.compile()


def main() -> None:
    initial_state: SupportState = {
        "customer_name": "Muthu",
        "message": "I need help with my account.",
        "response": "",
    }

    result = graph.invoke(initial_state)

    print("Graph result:")
    print(result)
    print("\nAssistant response:")
    print(result["response"])


# 7. Execute the graph.
if __name__ == "__main__":
    main()
```

`langgraph` already includes `typing-extensions` as a dependency. If your editor still reports that `TypedDict` is unavailable from `typing_extensions`, add it explicitly with:

```bash
uv add typing-extensions
```

## 7. Run the application

From the project root (`langgraph/`):

```bash
uv run python -m app.main
```

Or via the root entry point (`main.py`):

```bash
uv run main.py
```

Expected output (wording should match the code):

```text
Graph result:
{
    'customer_name': 'Muthu',
    'message': 'I need help with my account.',
    'response': 'Hello Muthu! Welcome to Customer Support. How can I help you?'
}

Assistant response:
Hello Muthu! Welcome to Customer Support. How can I help you?
```

The exact formatting of the printed dictionary may vary.

## 8. Understand what happened internally

1. `graph.invoke(initial_state)` starts a graph execution.
2. LangGraph places the supplied values into the graph state.
3. The `START` edge schedules `greet_customer`.
4. `greet_customer` reads `customer_name` from the state.
5. The node returns a partial state update containing `response`.
6. LangGraph applies that update to the shared state.
7. The edge to `END` completes the workflow.
8. `invoke()` returns the final state.

Important: `builder` is the graph definition. `graph` is the compiled, executable graph. You invoke the compiled graph, not the builder.

## 9. Your first practical exercise

Change the node so it creates a response based on the incoming message.

Requirements:

- If the message contains the word `refund`, return: `I can help you with your refund request.`
- Otherwise, return: `Thanks for contacting support. Please explain your issue.`
- Keep the same state schema and graph structure.

Test it with at least two different messages.

## 10. Completion checklist

- [x] Created/configured the `uv` virtual environment and renamed project in `pyproject.toml`.
- [x] Installed `langgraph` with `uv add langgraph`.
- [x] Created the `SupportState` schema in `app/main.py`.
- [x] Implemented the `greet_customer` node.
- [x] Connected `START` → `greet_customer` → `END`.
- [x] Compiled the graph.
- [x] Successfully ran `graph.invoke()` via `uv run python -m app.main`.
- [ ] Completed the conditional-response exercise.

## 11. Key takeaways

- LangGraph is a graph-based orchestration framework for stateful workflows and agents.
- State is the shared data passed through the workflow.
- Nodes perform work; edges control execution flow.
- `StateGraph` defines the workflow.
- `compile()` creates an executable graph.
- `invoke()` runs the graph synchronously.
- You do not need an LLM to create or understand a LangGraph workflow.

## 12. What comes next — Lesson 02

**Connect an LLM to LangGraph using OpenAI.**

We will:
- Run `uv add langchain-openai python-dotenv`.
- Configure the OpenAI API key through an environment file.
- Create a chat model.
- Build an LLM node.
- Pass the user's message to the model.
- Return the model's response through graph state.
- Handle basic configuration and API errors.

Do not add your API key directly to Python code or commit your `.env` file.

## Official references

- LangGraph overview: https://docs.langchain.com/oss/python/langgraph/overview
- LangGraph quickstart: https://docs.langchain.com/oss/python/langgraph/quickstart
- Graph API: https://docs.langchain.com/oss/python/langgraph/graph-api
