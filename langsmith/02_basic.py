from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
import os


# different project in langsmith for different LLM application
os.environ["LANGSMITH_PROJECT"] = "sequential-project"


load_dotenv()


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")


prompt1 = PromptTemplate(template = "Generate a detailed report on '{topic}'", input_variables = ["topic"])
prompt2 = PromptTemplate(template = "Generate 5 points summary on following text : \n\n {text}", input_variables = ["text"])
parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

config = {
    "run_name" : "sequential chain",
    "tags" : ["LLM app", "Report generation", "Report summarization"],
    "metadata" : {"model" : "gemini-2.5-flash-lite", "parser" : "StrOutputParser"}
}

result = chain.invoke({"topic" : "Rise of AI"}, config = config)

print(result)