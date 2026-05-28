from typing import Annotated, TypedDict
from dotenv import load_dotenv
import time
import os

os.chdir(r"C:\Learning\langgraph-learning")
# Load OPENAI_API_KEY from .env
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


# -----------------------------
# State Definition
# -----------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]


# -----------------------------
# Tools
# -----------------------------
@tool
def get_weather(city: str) -> str:
    """
    Returns weather information for a city
    """
    print(f"\n[TOOL START] get_weather({city})")

    # Simulate slow API
    time.sleep(5)

    print(f"[TOOL END] get_weather({city})")

    return f"The weather in {city} is 22°C"


@tool
def get_stock_price(symbol: str) -> str:
    """
    Returns stock price for a symbol
    """
    print(f"\n[TOOL START] get_stock_price({symbol})")

    # Simulate slow API
    time.sleep(5)

    print(f"[TOOL END] get_stock_price({symbol})")

    return f"The stock price of {symbol} is 200 USD"


tools = [get_weather, get_stock_price]


# -----------------------------
# LLM
# -----------------------------
llm = init_chat_model(
    model="gpt-4.1-mini",
    model_provider="openai"
)

llm_with_tools = llm.bind_tools(tools)


# -----------------------------
# Chatbot Node
# -----------------------------
def chatbot(state: State):
    response = llm_with_tools.invoke(state["messages"])

    return {
        "messages": [response]
    }


# -----------------------------
# Graph Builder
# -----------------------------
builder = StateGraph(State)

# Nodes
builder.add_node("chatbot_node", chatbot)

# IMPORTANT:
# ToolNode supports parallel tool execution automatically
builder.add_node("tools", ToolNode(tools))

# Flow
builder.add_edge(START, "chatbot_node")

builder.add_conditional_edges(
    "chatbot_node",
    tools_condition
)

builder.add_edge("tools", "chatbot_node")

# Compile graph
graph = builder.compile()


# -----------------------------
# Execute
# -----------------------------
user_message = {
    "role": "user",
    "content": "What is the weather in Paris and stock price of MSFT?"
}

result = graph.invoke({
    "messages": [user_message]
})

# -----------------------------
# Print Final Messages
# -----------------------------
print("\n\n========== FINAL CONVERSATION ==========\n")

for msg in result["messages"]:
    print(type(msg).__name__)
    print(msg.content)
    print("----------------------------------------")