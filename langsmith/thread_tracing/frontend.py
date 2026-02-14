import streamlit as st
from backend import chatbot, extract_all_threads
from langchain.messages import HumanMessage
import uuid
import os

# --------------------------------------------------------------------------------
# Separate tracing for different threads
os.environ["LANGSMITH_PROJECT"] = "Trace per thread"
# -------------------------------------------------------------------------------


# function to generate thread ID
def generate_thread_id():
    return uuid.uuid4()


# function to add thread into threads list
def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


# function to reset chat
def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


# function to load conversation based in given thread_id
def load_conversation(thread_id):
    conversations = chatbot.get_state(config = {"configurable" : {"thread_id" : thread_id}}).values
    if conversations.get("messages"):
        return conversations["messages"]
    else:
        return []


# ------------------------------- Session setup --------------------------------


# Initiate message_history list if not exists
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


# Add thread Id if not exists
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()


# threads for each conversation
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = extract_all_threads()


# Add current thread into threads list when chat loads
add_thread(st.session_state["thread_id"])


# -------------------------------- Sidebar -------------------------------------


# Display sidebar title
st.sidebar.title("LangGraph Chatbot")


# Reset chat if clicked
if st.sidebar.button("New Chat"):
    reset_chat()


# Display sidebar header
st.sidebar.header("My Conversations")


# Display all existing threads
for thread_id in st.session_state["chat_threads"][::-1]:    # display in reverse order
    # Load conversation of button is clicked
    if st.sidebar.button(str(thread_id)):
        # set current thread_id as session thread_id
        st.session_state["thread_id"] = thread_id
        # load conversation of current thread_id
        temp_messages = load_conversation(thread_id)
        # Fix the message format
        messages = []
        for msg in temp_messages:
            if isinstance(msg, HumanMessage):
                role = "user"
            else:
                role = "assistant"
            messages.append({"role" : role, "content" : msg.content})
        # Set message_history
        st.session_state["message_history"] = messages


# ---------------------------------- Main UI ------------------------------------


# loading the conversation history
if st.session_state["message_history"]:
    for message in st.session_state["message_history"]:
        with st.chat_message(message["role"]):
            st.text(message["content"])


# User inpit
user_input = st.chat_input("Type here")


if user_input:
    # Add the message to message_history
    st.session_state["message_history"].append({"role" : "user", "content": user_input})

    # Display user input
    with st.chat_message("user"):
        st.text(user_input)

    # ----------------------------------------------------------------------------------
    # Define config
    # Separate tracing for different threads
    CONFIG = {
        "configurable" : {"thread_id" : st.session_state["thread_id"]},
        "metadata" : {
            "thread_id" : st.session_state["thread_id"]
        },
        "run_name" : "chat_turn"
    }
    # ------------------------------------------------------------------------------------

    # Display LLM response
    with st.chat_message("assistant"):
        # stream the response
        ai_message = st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                {"messages" : [HumanMessage(content = user_input)]},
                config = CONFIG,
                stream_mode = "messages"    # define stream mode
            )
        )

    # Add AI response to message_history
    st.session_state["message_history"].append({"role" : "assistant", "content" : ai_message})