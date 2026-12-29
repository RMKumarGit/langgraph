# Lesson 02 — Integrate Groq LLM with LangGraph

> Project: Customer Support AI Agent  
> Stack: Python + LangGraph + LangChain Groq integration  
> Goal: Replace the static response node from Lesson 01 with a real LLM-powered node.

## 1. What you will build

In Lesson 01, the graph ran a Python function that generated a fixed response. In this lesson, the graph will call a Groq-hosted language model.

```text
User message
    |
    v
LangGraph state
    |
    v
generate_response node
    |
    v
ChatGroq
    |
    v
Groq API / selected model
    |
    v
AI response
    |
    v
Updated LangGraph state
```

Responsibilities:
- **LangGraph:** controls workflow execution and state updates.
- **ChatGroq:** provides a LangChain-compatible interface to Groq chat models.
- **Groq:** runs the selected model and returns its response.
- **python-dotenv:** loads local environment variables from `.env`.

We are using Groq rather than OpenAI. You do not need an OpenAI API key for this lesson.

## 2. Install dependencies with `uv`

From your project root (`langgraph/`), add `langchain-groq` and `python-dotenv` (`langgraph` was already added in Lesson 01):

```bash
uv add langchain-groq python-dotenv
```

If you are syncing an existing checkout that already has `pyproject.toml` and `uv.lock`, run:

```bash
uv sync
```

| Package | Responsibility |
|---|---|
| `langgraph` | Builds and executes the graph |
| `langchain-groq` | Connects LangChain chat-model interfaces to Groq |
| `python-dotenv` | Loads environment variables from `.env` |

The package is named `langchain-groq`; the Python import is `langchain_groq`. Dependencies and exact versions are recorded in `pyproject.toml` and `uv.lock` (no `requirements.txt` needed).

## 3. Configure your Groq API key securely

Create an API key in the Groq Console: https://console.groq.com/keys

Create `.env` in your project root:

```env
GROQ_API_KEY=your_actual_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

`openai/gpt-oss-20b` is an example model identifier shown in the current LangChain Groq integration reference. Model availability can change by account and over time. If it is unavailable to your account, choose a currently supported chat model from the Groq model catalogue and update `GROQ_MODEL`.

Create or update `.gitignore`:

```gitignore
.env
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
```

Never commit `.env` or paste your real key into source code, Markdown files, screenshots, Git commits, or chat messages.

Create `.env.example` with placeholders only:

```env
GROQ_API_KEY=replace_with_your_groq_api_key
GROQ_MODEL=replace_with_a_supported_groq_model_id
```

## 4. Project structure

Continue using the project from Lesson 01:

```text
langgraph/
├── app/
│   ├── __init__.py
│   └── main.py
├── lessons/
│   ├── 01-first-langgraph-workflow.md
│   └── 02-groq-llm-integration.md
├── .venv/
├── .env
├── .env.example
├── .gitignore
├── .python-version
├── main.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## 5. Understand the integration

Our Python code does not implement the language model. It sends messages to the Groq API through `ChatGroq`.

We will send two message types:
- **System message:** defines the assistant's role and behavior.
- **Human message:** contains the user's question and relevant context.

Groq returns an AI message. Our LangGraph node extracts its text and returns a partial state update.

## 6. Implement Groq integration

Replace the code in `app/main.py` with:

```python
import os

from dotenv import load_dotenv
from typing_extensions import TypedDict

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END


# 1. Load variables from the project's .env file.
load_dotenv()


# 2. Read and validate configuration.
groq_api_key = os.getenv("GROQ_API_KEY")
groq_model = os.getenv("GROQ_MODEL")

if not groq_api_key:
    raise ValueError(
        "GROQ_API_KEY is missing. Add it to your project .env file."
    )

if not groq_model:
    raise ValueError(
        "GROQ_MODEL is missing. Add a supported model ID to your .env file."
    )


# 3. Initialize the Groq chat model.
llm = ChatGroq(
    model=groq_model,
    temperature=0.3,
    max_retries=2,
    api_key=groq_api_key,
)


# 4. Define the graph state.
class SupportState(TypedDict):
    customer_name: str
    message: str
    response: str


# 5. Create a node that calls the LLM.
def generate_response(state: SupportState) -> dict:
    system_prompt = """
    You are a helpful customer support assistant.

    Your responsibilities:
    - Answer clearly and politely.
    - Keep responses easy to understand.
    - If you do not know an answer, say so.
    - Do not invent company policies or make unsupported promises.
    """

    human_prompt = f"""
    Customer name: {state["customer_name"]}

    Customer message: {state["message"]}
    """

    ai_message = llm.invoke(
        [
            ("system", system_prompt),
            ("human", human_prompt),
        ]
    )

    return {
        "response": ai_message.content
    }


# 6. Build the graph.
builder = StateGraph(SupportState)

builder.add_node("generate_response", generate_response)

builder.add_edge(START, "generate_response")
builder.add_edge("generate_response", END)


# 7. Compile the graph.
graph = builder.compile()


def main() -> None:
    initial_state: SupportState = {
        "customer_name": "Muthu",
        "message": "What is an AI agent? Explain it simply.",
        "response": "",
    }

    result = graph.invoke(initial_state)

    print("\nCustomer:")
    print(result["message"])

    print("\nAI Assistant:")
    print(result["response"])


# 8. Execute the graph.
if __name__ == "__main__":
    main()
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

The exact response will vary because the model generates it dynamically. You should see output similar to:

```text
Customer:
What is an AI agent? Explain it simply.

AI Assistant:
An AI agent is a software system that can understand
a task, decide what actions to take, and use tools
to complete the task...
```

If you receive an authentication, model, quota, or rate-limit error, check the error details and your Groq account/model access. Do not print or share your API key while debugging.

## 8. Understand the important code

### A. Load environment variables

```python
from dotenv import load_dotenv

load_dotenv()
```

This loads values from `.env` into the process environment. We can then read them with `os.getenv()`.

### B. Initialize ChatGroq

```python
llm = ChatGroq(
    model=groq_model,
    temperature=0.3,
    max_retries=2,
    api_key=groq_api_key,
)
```

- `model`: the model identifier supported by Groq.
- `temperature`: controls response randomness. A lower value is generally useful for more consistent support responses.
- `max_retries`: configures retries for supported transient failures.
- `api_key`: authenticates requests. Here it comes from the environment, not a hardcoded string.

### C. Invoke the model

```python
ai_message = llm.invoke(
    [
        ("system", system_prompt),
        ("human", human_prompt),
    ]
)
```

`invoke()` sends the messages to the configured model and returns an AI message object.

### D. Return the result to LangGraph

```python
return {
    "response": ai_message.content
}
```

The node returns a partial update. LangGraph merges this update into graph state and returns the final state from `graph.invoke()`.

## 9. Important: Two different invocations

```python
ai_message = llm.invoke(messages)
```

This calls the Groq model.

```python
result = graph.invoke(initial_state)
```

This executes the LangGraph workflow.

The first is an LLM request. The second is a graph execution. The graph node makes the LLM request as one of its operations.

This distinction is important when debugging and designing larger agent workflows.

## 10. Practical exercises

Complete these before moving to Lesson 03.

### Exercise 1 — Change the system prompt

Make the assistant behave as a technical support specialist.

### Exercise 2 — Ask different questions

Test:
1. What is LangGraph?
2. Explain Python decorators.
3. How do I reset my password?
4. I have a problem with my account.

Observe how the response changes.

### Exercise 3 — Change the temperature

Try `temperature=0`, then `temperature=0.8`. Compare the responses using the same prompt.

### Exercise 4 — Add customer context

Add a `customer_type` field to `SupportState` and pass it into the human prompt. For example, the assistant should know whether the customer is a new user or an existing user.

### Exercise 5 — Inspect the AI message

Temporarily print:

```python
print(ai_message)
print(ai_message.response_metadata)
```

Inspect response metadata, including token usage when provided by the provider. Do not expose credentials in logs.

## 11. Common errors

| Error | What to check |
|---|---|
| `ModuleNotFoundError` | Run `uv sync` and execute with `uv run python -m app.main` |
| Missing API key | Check `.env` spelling and `load_dotenv()` |
| Authentication error | Verify the key in Groq Console; regenerate it if exposed |
| Model not found | Check the model ID and account availability |
| Rate limit / quota error | Check account limits and retry policy |
| Network / timeout error | Check connectivity and retry later |

## 12. Completion checklist

- [x] Installed `langchain-groq` with `uv add langchain-groq`.
- [x] Installed `python-dotenv` with `uv add python-dotenv`.
- [x] Created `.env` and `.env.example`.
- [x] Added `GROQ_API_KEY` securely.
- [x] Configured a supported `GROQ_MODEL`.
- [x] Updated `.gitignore`.
- [x] Initialized `ChatGroq`.
- [x] Called the model from a LangGraph node (`generate_response`).
- [x] Returned the model output through graph state.
- [x] Successfully ran the application via `uv run python -m app.main`.
- [ ] Tested multiple user messages.
- [ ] Understood the difference between `llm.invoke()` and `graph.invoke()`.

## 13. Key takeaways

- LangGraph does not require OpenAI specifically.
- Groq can be used as the model provider.
- `ChatGroq` provides the integration between LangChain's chat model interface and Groq.
- A LangGraph node can call an external LLM.
- The LLM response can be returned as a state update.
- API keys belong in environment variables, not source code.
- The graph controls execution; the LLM generates language-model responses.

## 14. What comes next — Lesson 03

**State Management and Reducers in LangGraph**

We will improve our graph state design and learn:
- Why state is required.
- `TypedDict` and state schemas.
- Updating multiple state fields.
- Partial state updates.
- Reducers and how state updates are merged.
- `Annotated` and reducer functions.
- The `add_messages` reducer.
- Why message history needs a reducer.
- Practical state-management exercises.

This prepares our application for conversation history, tool calling, memory, and multi-agent workflows.

## Official documentation

- LangChain Groq integration: https://docs.langchain.com/oss/python/integrations/chat/groq
- Groq API documentation: https://console.groq.com/docs
- Groq model catalogue: https://console.groq.com/docs/models
- Groq API keys: https://console.groq.com/keys
- LangGraph Graph API: https://docs.langchain.com/oss/python/langgraph/graph-api
