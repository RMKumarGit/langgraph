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
