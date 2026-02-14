from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchResults
import datetime


load_dotenv()


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")


search_tool = DuckDuckGoSearchResults(max_results = 3, name="duckduckgo_search")


@tool
def get_system_time(format: str = "%Y-%m-%d %H:%M:%S"):
    """ Returns the current date and time in the specified format """
    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime(format)
    return formatted_time


tools = [search_tool, get_system_time]


agent = create_agent( 
    model,
    tools,
    system_prompt = "You are a helpful assistant. Be concise and accurate."
)


response = agent.invoke({"messages": [{"role": "user", "content": "When was SpaceX's last launch and how many days ago was that from this instant?"}]})


print(response["messages"])