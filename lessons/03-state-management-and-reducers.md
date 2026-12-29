# Lesson 03 — State Management and Reducers in LangGraph

> Project: Customer Support AI Agent  
> Stack: Python + LangGraph + Groq  
> Goal: Understand shared graph state, partial updates, reducers, and message handling.

## 1. What you will build

In Lessons 01 and 02, our graph had one main node and a small state schema. In this lesson, we will build a multi-node workflow where nodes read and update different parts of shared state.

```text
START
  |
  v
analyze_request
  |
  v
generate_response (Groq)
  |
  v
END
```

Our state will hold customer name, customer message, detected request category, priority, AI response, and processing steps.

## 2. What is graph state?

State is the shared data structure for one graph execution. Nodes receive the current state and return updates.

```text
Initial state -> Node A -> updates applied -> Node B -> final state
```

State is not automatically a permanent database or long-term memory. Persistence across graph invocations is a separate capability that we will cover later with checkpointers.

## 3. TypedDict: define the state schema

```python
from typing_extensions import TypedDict

class SupportState(TypedDict):
    customer_name: str
    message: str
    response: str
```

`TypedDict` describes expected keys and value types for static type checking and editor assistance. It does not create a database or automatically validate every runtime value.

## 4. Default state update behavior

A state key without a reducer uses replacement semantics.

```python
class ExampleState(TypedDict):
    response: str
```

If one node returns `{"response": "First response"}` and a later node returns `{"response": "Updated response"}`, the later value replaces the earlier value.

This is useful for fields where the latest value should win, such as a current status or final answer.

## 5. Partial state updates

A node does not need to return every key in the state.

```python
class SupportState(TypedDict):
    customer_name: str
    message: str
    category: str
    response: str


def classify_request(state: SupportState) -> dict:
    message = state["message"].lower()

    if "refund" in message:
        category = "refund"
    elif "password" in message:
        category = "account"
    else:
        category = "general"

    return {"category": category}
```

Only `category` is updated. Other state fields remain available to subsequent nodes.

## 6. Build a multi-node workflow using Groq

Continue with the `.env` and `uv` environment from Lesson 02 (verify dependencies are synced if needed):

```bash
uv sync
```

Replace `app/main.py` with:

```python
import os

from dotenv import load_dotenv
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
groq_model = os.getenv("GROQ_MODEL")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")
if not groq_model:
    raise ValueError("GROQ_MODEL is missing from .env")

llm = ChatGroq(
    model=groq_model,
    temperature=0.3,
    max_retries=2,
    api_key=groq_api_key,
)


class SupportState(TypedDict):
    customer_name: str
    message: str
    category: str
    priority: str
    response: str
    processing_steps: list[str]


def analyze_request(state: SupportState) -> dict:
    message = state["message"].lower()

    if "refund" in message or "payment" in message:
        category = "billing"
    elif "password" in message or "login" in message:
        category = "account"
    else:
        category = "general"

    priority = "high" if "urgent" in message or "immediately" in message else "normal"

    return {
        "category": category,
        "priority": priority,
        "processing_steps": ["Request analyzed"],
    }


def generate_response(state: SupportState) -> dict:
    system_prompt = """
    You are a helpful customer support assistant.
    Answer politely and clearly. Do not invent company policies.
    If you do not know a policy, explain that the support team needs to confirm it.
    """

    human_prompt = f"""
    Customer name: {state['customer_name']}
    Customer message: {state['message']}
    Request category: {state['category']}
    Priority: {state['priority']}
    Write a helpful response to the customer.
    """

    ai_message = llm.invoke([
        ("system", system_prompt),
        ("human", human_prompt),
    ])

    return {
        "response": ai_message.content,
        "processing_steps": ["AI response generated"],
    }


builder = StateGraph(SupportState)
builder.add_node("analyze_request", analyze_request)
builder.add_node("generate_response", generate_response)
builder.add_edge(START, "analyze_request")
builder.add_edge("analyze_request", "generate_response")
builder.add_edge("generate_response", END)
graph = builder.compile()


def main() -> None:
    initial_state: SupportState = {
        "customer_name": "Muthu",
        "message": "My payment failed. I need an urgent update.",
        "category": "",
        "priority": "",
        "response": "",
        "processing_steps": [],
    }

    result = graph.invoke(initial_state)
    print("\nCategory:", result["category"])
    print("Priority:", result["priority"])
    print("Processing steps:", result["processing_steps"])
    print("\nAI response:")
    print(result["response"])


if __name__ == "__main__":
    main()
```

Run from the project root (`langgraph/`):

```bash
uv run python -m app.main
```

Or via the root entry point (`main.py`):

```bash
uv run main.py
```

### Important observation

Both nodes return a value for `processing_steps`. Without a reducer, the second node's list replaces the first node's list. The final value will normally be `["AI response generated"]`.

## 7. What is a reducer?

A reducer defines how LangGraph combines a new update with the existing value of a state key.

```text
Existing value + New update -> Reducer -> Combined value
```

Without a reducer, the latest update replaces the old value. With a reducer, LangGraph combines the values according to the reducer function.

## 8. Implement a reducer using Annotated and operator.add

Add these imports:

```python
import operator
from typing import Annotated
```

Change the state field to:

```python
processing_steps: Annotated[list[str], operator.add]
```

Keep both node returns unchanged. `operator.add` concatenates the list updates, so the final value becomes:

```python
[
    "Request analyzed",
    "AI response generated"
]
```

`Annotated` attaches reducer metadata to the state field. `operator.add` is the reducer in this example; for lists, it concatenates the old and new lists.

## 9. Reducers and parallel updates

Reducers are especially useful when multiple nodes update the same state key, including parallel graph branches.

```python
def node_a(state):
    return {"processing_steps": ["A completed"]}


def node_b(state):
    return {"processing_steps": ["B completed"]}
```

If parallel nodes update a key without an appropriate reducer, LangGraph can raise an `INVALID_CONCURRENT_GRAPH_UPDATE` error. A list reducer such as `operator.add` allows the updates to be combined. When execution is parallel, do not assume a particular ordering unless your graph design guarantees it.

## 10. Message state and add_messages reducer

Conversational applications usually need a list of messages rather than a single message string. LangGraph provides the `add_messages` reducer. It adds new messages, understands LangChain message objects, and supports message IDs and updates to existing messages.

Create `app/message_demo.py`:

```python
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
    result = graph.invoke({
        "messages": [HumanMessage(content="Hello, I need support.")]
    })

    for message in result["messages"]:
        print(type(message).__name__, ":", message.content)


if __name__ == "__main__":
    main()
```

Run:

```bash
uv run python -m app.message_demo
```

Expected output:

```text
HumanMessage : Hello, I need support.
AIMessage : You said: Hello, I need support.
```

The original human message is retained and the assistant message is added. This demo uses a simple Python node to focus on message handling; a later lesson will connect message history to Groq.

## 11. MessagesState shortcut

LangGraph also provides `MessagesState`, a prebuilt state schema for message-based graphs.

```python
from langgraph.graph import MessagesState


class ChatState(MessagesState):
    customer_name: str
    customer_id: str
```

`MessagesState` already provides a `messages` field using the `add_messages` reducer. Use it when your graph is primarily conversational and you want to extend the built-in message state with additional fields.

## 12. State concepts comparison

| Concept | Behavior | Example use |
|---|---|---|
| `TypedDict` | Defines state schema | Customer support data |
| Partial update | Updates selected keys | Set request category |
| Default update | Replaces previous value | Current response |
| `Annotated` | Attaches metadata to a field | Configure reducer |
| `operator.add` | Combines values using addition | Append list entries |
| `add_messages` | Message-aware merging | Chat history |
| `MessagesState` | Prebuilt message state | Conversational agents |

## 13. Practical exercises

### Exercise 1 — Add customer information

Add `customer_type: str` and `customer_email: str` to `SupportState`, then pass values through the initial state.

### Exercise 2 — Add a validation node

Create a `validate_customer` node. Check whether `customer_email` contains `@` and return `{"customer_valid": True}` or `{"customer_valid": False}`. Add `customer_valid` to the state schema.

### Exercise 3 — Add processing history

Add another processing step in a new node and confirm all entries are preserved using `operator.add`.

### Exercise 4 — Experiment with replacement

Temporarily remove the reducer from `processing_steps`. Run the workflow and observe how the latest update replaces the previous value.

### Exercise 5 — Experiment with messages

Add a second `HumanMessage` and inspect how `add_messages` preserves conversation messages.

## 14. Completion checklist

- [ ] Understand what graph state represents.
- [ ] Understand `TypedDict`.
- [ ] Understand how nodes read state.
- [ ] Understand partial state updates.
- [ ] Understand default replacement behavior.
- [x] Implemented a multi-node graph.
- [x] Implemented `Annotated` with `operator.add`.
- [x] Verified processing steps are preserved.
- [x] Implemented a message graph using `add_messages`.
- [ ] Understand `MessagesState`.
- [ ] Completed the practical exercises.

## 15. Key takeaways

1. State is the shared data structure for a graph execution.
2. Nodes read the current state and return updates.
3. Nodes generally return only the keys they need to update.
4. A state key without a reducer uses replacement semantics.
5. Reducers define how updates are combined with existing values.
6. `Annotated` attaches reducer metadata to a state field.
7. `operator.add` can append list updates.
8. `add_messages` provides message-aware merging.
9. `MessagesState` is a convenient prebuilt schema for chat applications.
10. State management is not the same as persistent memory.

## 16. What comes next — Lesson 04

**Conditional Routing and Dynamic Workflows**

We will implement:
- Normal edges versus conditional edges.
- Routing functions.
- `add_conditional_edges()`.
- Multiple destination nodes.
- Routing based on LLM output.
- `Command` for combined state updates and routing.
- A support workflow that routes billing, account, and general requests to different nodes.

## Official documentation

- Graph API and state: https://docs.langchain.com/oss/python/langgraph/graph-api
- Graph concepts: https://docs.langchain.com/oss/python/langgraph/overview
- Graph API usage: https://docs.langchain.com/oss/python/langgraph/use-graph-api
- Message state reference: https://reference.langchain.com/python/langgraph/graph/message/MessagesState
