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
