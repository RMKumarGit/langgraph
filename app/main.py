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

    if any(
        word in message
        for word in ["refund", "payment", "invoice", "billing", "charged"]
    ):
        category = "billing"
    elif any(
        word in message
        for word in ["password", "login", "sign in", "account"]
    ):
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

    ai_message = llm.invoke(
        [
            ("system", system_prompt),
            ("human", human_prompt),
        ]
    )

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
