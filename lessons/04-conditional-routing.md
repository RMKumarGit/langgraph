# Lesson 04 — Conditional Routing and Dynamic Workflows in LangGraph

> Project: Customer Support AI Agent  
> Stack: Python + LangGraph + Groq  
> Goal: Route requests to different nodes based on graph state.

## 1. What you will build

Our earlier graph followed a fixed path:

```text
START -> analyze_request -> generate_response -> END
```

Now it will choose a specialist node dynamically:

```text
START -> analyze_request -> route_request
                              |-> billing_support -> END
                              |-> account_support -> END
                              |-> general_support -> END
                              |-> clarification -> END
```

## 2. Normal edges vs conditional edges

A normal edge always chooses the same destination:

```python
builder.add_edge("analyze_request", "generate_response")
```

A conditional edge calls a routing function to choose a destination:

```python
builder.add_conditional_edges(
    "analyze_request",
    route_request,
    {
        "billing": "billing_support",
        "account": "account_support",
        "general": "general_support",
        "unclear": "clarification",
    },
)
```

The routing function returns a route key. The path map translates that key into a registered node name.

## 3. Prepare the environment

Use the same `uv` environment and `.env` from Lesson 02 (verify dependencies are synced if needed):

```bash
uv sync
```

Your `.env` should contain the key and a model ID that already worked for you:

```env
GROQ_API_KEY=your_actual_groq_api_key
GROQ_MODEL=your_supported_groq_model_id
```

Never commit `.env` or paste your real key into source code, Markdown, screenshots, Git commits, or chat messages.

## 4. Implement the workflow

Replace `app/main.py` with this complete example:

```python
import os
from typing import Literal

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
    response: str


# Simple rule-based classification keeps this lesson focused
# on routing. We will explore LLM-based classification later.
def analyze_request(state: SupportState) -> dict:
    message = state["message"].lower().strip()

    if any(word in message for word in [
        "refund", "payment", "invoice", "billing", "charged"
    ]):
        category = "billing"
    elif any(word in message for word in [
        "password", "login", "sign in", "account"
    ]):
        category = "account"
    elif len(message) < 5 or message in {"help", "?"}:
        category = "unclear"
    else:
        category = "general"

    return {"category": category}


def route_request(
    state: SupportState,
) -> Literal["billing", "account", "general", "unclear"]:
    category = state["category"]

    if category == "billing":
        return "billing"
    if category == "account":
        return "account"
    if category == "unclear":
        return "unclear"
    return "general"


def create_support_response(
    state: SupportState,
    specialist: str,
) -> dict:
    system_prompt = f"""
    You are a helpful {specialist} customer support specialist.
    Answer politely and clearly.
    Do not invent company policies, account details, or payment status.
    If you do not know a policy or cannot access an account, say so.
    """

    human_prompt = f"""
    Customer name: {state["customer_name"]}
    Customer message: {state["message"]}
    Request category: {state["category"]}

    Provide a helpful response appropriate for your support area.
    """

    ai_message = llm.invoke([
        ("system", system_prompt),
        ("human", human_prompt),
    ])

    return {"response": ai_message.content}


def billing_support(state: SupportState) -> dict:
    return create_support_response(state, "billing and payments")


def account_support(state: SupportState) -> dict:
    return create_support_response(state, "account access")


def general_support(state: SupportState) -> dict:
    return create_support_response(state, "general")


def clarification(state: SupportState) -> dict:
    return {
        "response": (
            "I'd be happy to help. Could you provide more detail "
            "about the issue you are experiencing?"
        )
    }


builder = StateGraph(SupportState)

builder.add_node("analyze_request", analyze_request)
builder.add_node("billing_support", billing_support)
builder.add_node("account_support", account_support)
builder.add_node("general_support", general_support)
builder.add_node("clarification", clarification)

builder.add_edge(START, "analyze_request")

builder.add_conditional_edges(
    "analyze_request",
    route_request,
    {
        "billing": "billing_support",
        "account": "account_support",
        "general": "general_support",
        "unclear": "clarification",
    },
)

builder.add_edge("billing_support", END)
builder.add_edge("account_support", END)
builder.add_edge("general_support", END)
builder.add_edge("clarification", END)

graph = builder.compile()


def main() -> None:
    initial_state: SupportState = {
        "customer_name": "Muthu",
        "message": "I was charged twice for my subscription. Can I get a refund?",
        "category": "",
        "response": "",
    }

    result = graph.invoke(initial_state)

    print("Detected category:", result["category"])
    print("\nAssistant response:")
    print(result["response"])

    # Optional: print the possible graph structure as Mermaid.
    print("\nGraph structure:")
    print(graph.get_graph().draw_mermaid())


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

The detected category for the sample message should be `billing`. The exact model response will vary.

## 5. Understand the routing function

```python
def route_request(state: SupportState):
    category = state["category"]

    if category == "billing":
        return "billing"
    if category == "account":
        return "account"
    if category == "unclear":
        return "unclear"
    return "general"
```

This function reads the latest state and returns a route key. It does not execute a node or call the LLM. LangGraph uses the returned key and path map to schedule the destination node.

## 6. Understand add_conditional_edges()

```python
builder.add_conditional_edges(
    "analyze_request",  # node after which routing is evaluated
    route_request,      # function that chooses a route
    {                   # route key -> registered node name
        "billing": "billing_support",
        "account": "account_support",
        "general": "general_support",
        "unclear": "clarification",
    },
)
```

All destinations must be registered with `add_node()`. The route keys returned by the function must match the path-map keys.

## 7. Test all routes

Change `message` in the initial state and run again:

| Message | Expected category | Destination |
|---|---|---|
| `I need a refund for my payment` | billing | billing_support |
| `I cannot log in to my account` | account | account_support |
| `Explain how your service works` | general | general_support |
| `Help` | unclear | clarification |

This keyword classifier is deliberately simple. It can misclassify real requests. Later, we will implement LLM-based intent classification and structured routing.

## 8. Conditional edges vs Command

LangGraph also supports returning `Command` from a node to combine a state update and a routing decision:

```python
from typing import Literal
from langgraph.types import Command


def analyze_and_route(
    state: SupportState,
) -> Command[Literal["billing_support", "general_support"]]:

    if "refund" in state["message"].lower():
        return Command(
            update={"category": "billing"},
            goto="billing_support",
        )

    return Command(
        update={"category": "general"},
        goto="general_support",
    )
```

Use `add_conditional_edges()` when routing is a separate step after a node. Use `Command` when a node should update state and choose its next destination together. For the `Command` approach, register the node and its possible destinations, but do not also add a separate conditional edge for that same routing decision.

## 9. Design considerations

- Keep routing functions small and predictable.
- Return only route keys represented in the path map.
- Register every destination node.
- Include a fallback route for unclear input.
- Keep lengthy business logic out of routing functions.
- A Mermaid graph shows possible paths, not which path a particular invocation took.
- Treat user messages as untrusted input; a message alone must not authorize sensitive actions.

## 10. Practical exercises

1. Add a `technical` category for messages containing `error`, `bug`, `crash`, or `not working`. Create `technical_support`.
2. Add a `delivery` category and `delivery_support` node. Test with "Where is my order?"
3. Ensure empty messages and short unclear messages go to `clarification`.
4. Print the Mermaid graph and identify every possible path.
5. Explain what the routing function and path map each do.

## 11. Completion checklist

- [ ] Understand normal edges and conditional edges.
- [x] Implemented `add_conditional_edges()`.
- [x] Created a routing function and path map.
- [x] Registered multiple specialist nodes.
- [ ] Tested billing, account, general, and unclear routes.
- [x] Visualized the graph using Mermaid.
- [ ] Understand the difference between conditional edges and `Command`.

## 12. Key takeaways

1. Normal edges define fixed transitions.
2. Conditional edges allow dynamic execution paths.
3. A routing function reads state and returns a route key.
4. The path map connects route keys to registered node names.
5. Different nodes can handle different responsibilities.
6. `Command` can combine state updates and routing.

## 13. What comes next — Lesson 05

**Conversation History and Stateful Chatbot**

We will:
- Use `MessagesState` and `add_messages`.
- Connect conversation messages to Groq.
- Maintain multi-turn conversations.
- Understand thread IDs.
- Distinguish graph state from persisted conversation history.
- Introduce checkpointing for conversation continuity.
- Build a chatbot that can use earlier messages in the same conversation.

## Official documentation

- LangGraph Graph API: https://docs.langchain.com/oss/python/langgraph/graph-api
- LangGraph overview: https://docs.langchain.com/oss/python/langgraph/overview
- LangGraph Command reference: https://reference.langchain.com/python/langgraph/types/Command
- Groq chat integration: https://docs.langchain.com/oss/python/integrations/chat/groq
