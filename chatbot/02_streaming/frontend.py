import streamlit as st
from backend import chatbot
from langchain.messages import HumanMessage


CONFIG = {"configurable" : {"thread_id" : "1"}}


# Initiate message_history list
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


# loading the conversation history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])


user_input = st.chat_input("Type here")


if user_input:
    # Add the message to message_history
    st.session_state["message_history"].append({"role" : "user", "content": user_input})
    # Display user input
    with st.chat_message("user"):
        st.text(user_input)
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