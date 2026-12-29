import operator
import os
from typing import Annotated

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
    processing_steps: Annotated[list[str], operator.add]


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
    Customer name: {state["customer_name"]}
    Customer message: {state["message"]}
    Request category: {state["category"]}
    Priority: {state["priority"]}
    Write a helpful response to the customer.
    """

    ai_message = llm.invoke(
        [
            ("system", system_prompt),
            ("human", human_prompt),
        ]
    )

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
