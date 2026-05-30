import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import os
from dotenv import load_dotenv

load_dotenv()

## Langchain Tracking
os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY')
os.environ['LANGCHAIN_TRACKING_V2'] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Q&A Chatbot With Groq API"
groq_api_key = os.getenv('GROQ_API_KEY')


prompt = ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant please respond a user queries"),
        ("user","Question:{question}")
    ]
)

def generate_response(question,api_key,llm):
    model = ChatGroq(model=llm,groq_api_key=api_key)
    output_parser = StrOutputParser()
    chain =  prompt|model|output_parser
    answer = chain.invoke({"question":question})
    return answer

##Streamlit Configuration

st.title ="Q&A Chatbot With Groq API"
st.sidebar.title("Settings")

llm = st.sidebar.selectbox("Select an Groq API Model",["openai/gpt-oss-120b","llama-3.3-70b-versatile","qwen/qwen3-32b","meta-llama/llama-4-scout-17b-16e-instruct","llama-3.1-8b-instant"])

st.write("Go ahead and ask any question")
user_input = st.text_input("Ask Something:")

if user_input:
    response = generate_response(user_input,groq_api_key,llm)
    st.write(response)
else:
    st.write("Please provide the query")