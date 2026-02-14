from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
import os

from langsmith import traceable     # key import


# different project in langsmith for different LLM application
os.environ["LANGSMITH_PROJECT"] = "RAG"


load_dotenv()


# decorator to trace load_pdf component
@traceable(name = "load_pdf")
def load_pdf(path : str):
    loader = PyPDFLoader(path)
    return loader.load()  # list[Document]


# decorator to trace split_documents component
@traceable(name = "split_documents")
def split_documents(docs, chunk_size = 1000, chunk_overlap = 150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size, 
        chunk_overlap = chunk_overlap
    )
    return splitter.split_documents(docs)


# decorator to trace build_vectorstore component
@traceable(name = "build_vectorstore")
def build_vectorstore(splits):
    embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-mpnet-base-v2")
    vector_store = FAISS.from_documents(splits, embeddings)
    return vector_store


# decorator to trace setup_pipeline component
# build vector store given PDF file
@traceable(name = "setup_pipeline")
def setup_pipeline(pdf_path : str):
    docs = load_pdf(pdf_path)
    splits = split_documents(docs)
    vector_store = build_vectorstore(splits)
    return vector_store


# function to format retrieved docs
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


@traceable(name = "RAG run")
def rag_run(pdf_path : str, question : str):
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

    vectorstore = setup_pipeline(pdf_path)
    retriever = vectorstore.as_retriever(search_type = "similarity", search_kwargs={"k" : 2})

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
        ("human", "Question : {question} \n\n Context : \n{context}")
    ])

    # parallel runnable
    parallel = RunnableParallel({
        "context" : retriever | RunnableLambda(format_docs),
        "question" : RunnablePassthrough()
    })

    chain = parallel | prompt | model | StrOutputParser()

    config = {"run_name" : "PDF RAG"}

    return chain.invoke(question, config = config)






if __name__ == "__main__":
    question = "Give me some information about person's publication?"
    PDF_PATH = "langsmith\\resume.pdf"
    result = rag_run(PDF_PATH, question)
    print(result)