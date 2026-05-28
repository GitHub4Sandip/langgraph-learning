from typing import Annotated, TypedDict

from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command


from dotenv import load_dotenv
import os

os.chdir(r"C:\Learning\langgraph-learning")
load_dotenv()

class State(TypedDict):
    # Messages have the type "list"
    # The 'add_messages' function in the annotation defines how this state key should be updated (In this case it appends messages to the list, rather than overwriting them)
    messages: Annotated[list, add_messages]

@tool
def get_stock_price(symbol: str) -> float:
    ''' Returns the current stock price of a given symbol
    :param symbol:
    :return: current stock price
    '''
    return {
        "MSFT": 200.3,
        "AAPL": 100.4,
        "AMZN": 150.0,
        "RIL": 87.6,
    }.get(symbol, 0.0)

@tool
def buy_stocks(symbol: str, quantity: int, total_price: float) -> str:
    ''' Buy stocks given the stock symbol and quantity
    :param symbol:
    :param quantity:
    '''
    decision = interrupt(f"Approve buying {quantity} {symbol} stocks for {total_price} ?")
    if decision == "yes":
        return f"You bought {quantity} shares of {symbol} at ${total_price}"
    else:
        return "Buying Declined !"

tools = [get_stock_price, buy_stocks]

llm = init_chat_model(
    model="gpt-4.1-mini",
    model_provider="openai"
)
llm_with_tools = llm.bind_tools(tools)

def chatbot(state: State):
    msg = llm_with_tools.invoke(state["messages"])
    return {"messages": msg}

memory = MemorySaver()

builder = StateGraph(State)
builder.add_node("chatbot_node", chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot_node")
builder.add_conditional_edges("chatbot_node", tools_condition)
builder.add_edge("tools", "chatbot_node")
builder.add_edge("chatbot_node", END)
graph = builder.compile(checkpointer=memory)

config = { 'configurable': { 'thread_id':1 } }

# Step 1: User asks price
message = {"role": "user", "content": "Whats the current price of 1 MSFT stocks?"}
response = graph.invoke({"messages": [message]}, config=config)
print(response["messages"][-1].content)

# Step 2: User asks to buy
message = {"role": "user", "content": "Buy 10 MSFT stocks at current price"}
response = graph.invoke({"messages": [message]}, config=config)
print(response.get("__interrupt__"))
decision = input("Approve (yes/no): ")
response = graph.invoke(Command(resume=decision), config=config)
print(response["messages"][-1].content)




