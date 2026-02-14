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
    # Execute graph
    response = chatbot.invoke({"messages" : [HumanMessage(content = user_input)]}, config=CONFIG)
    # Extract AI response
    ai_message = response["messages"][-1].content
    # Append AI response to message_history
    st.session_state["message_history"].append({"role" : "assistant", "content": ai_message})
    # Display AI response
    with st.chat_message('assistant'):
        st.text(ai_message)