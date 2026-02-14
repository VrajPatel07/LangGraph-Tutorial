from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langgraph.types import interrupt, Command
import requests


load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-lite")


@tool
def get_stock_price(symbol : str) -> dict:
    """
    Fetch latest stock price for a given symbol using Alpha Vantage with API key in the URL
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=KSJOYZQKQ7XDMP9L"
    result = requests.get(url)
    return result.json()


@tool
def purchase_stock(symbol : str, quantity : int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP
    Before confirming the purchase, this tool will interrupt and wait for a human decision ("yes" / anything else)
    """

    # This pause the graph execution and returns control to the caller
    decision = interrupt(f"Approve buying {quantity} shares of {symbol}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            "status" : "success",
            "message" : f"Purchase order placed for {quantity} shares of {symbol}",
            "symbol" : symbol,
            "quantity" : quantity
        }
    else:
        return {
            "status" : "cancelled",
            "message" : f"Purchase order placed for {quantity} shares of {symbol} was declined by human",
            "symbol" : symbol,
            "quantity" : quantity
        }
    

tools = [get_stock_price, purchase_stock]
llm_with_tools = model.bind_tools(tools)


class ChatState(TypedDict):
    messages : Annotated[list[HumanMessage | AIMessage | SystemMessage], add_messages]


def chat_node(state : ChatState):
    """LLM node that may answer or request a tool call"""
    messages = state["messages"]
    message = llm_with_tools.invoke(messages)
    return {"messages" : [message]}


tool_node = ToolNode(tools)

checkpointer = MemorySaver()


graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")
graph.add_edge("chat_node", END)


chatbot = graph.compile(checkpointer=checkpointer)



if __name__ == "__main__":

    while True:
        user_input = input("You : ")
        if user_input.lower().strip() in ["exit", "quit", "stop"]:
            print("Goodbye!")
            break

        state = {"messages" : [HumanMessage(content = user_input)]}

        result = chatbot.invoke(state, config = {"configurable" : {"thread_id" : "1"}})

        # check for HITL interrupt
        interrupts = result.get("__interrupt__", [])

        if interrupts:
            # Out interrupt payload is the string we passed to interrupt(...)
            prompt_to_human = interrupts[0].value
            print(f"HITL : {prompt_to_human}")
            decision = input("Your decision : ").strip().lower()
            # resume graph execution given human decision
            result = chatbot.invoke(
                Command(resume = decision),
                config = {"configurable" : {"thread_id" : "1"}}
            )

        # Get the latest message from assistant
        last_message = result["messages"][-1].content
        print(f"Bot : {last_message}")