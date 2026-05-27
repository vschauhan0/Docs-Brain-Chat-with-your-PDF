from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage
from langchain.chains import (
    create_retrieval_chain,
    create_history_aware_retriever
)

from langchain.chains.combine_documents import (
    create_stuff_documents_chain
)
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
import os

load_dotenv()

st.title('RAG Q n A chatbot with GROQ LLM')
st.subheader('Created by - Vansh Chauhan')
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

model=ChatGroq(model='llama-3.1-8b-instant')
session_id=st.text_input('Please provide session id',value='default')

if 'store' not in st.session_state:
    st.session_state.store={}

uploaded_file=st.file_uploader("Upload your PDF",type='pdf')
if uploaded_file:
    temp_pdf='./temp.pdf'
    with open(temp_pdf,'wb') as f:
        f.write(uploaded_file.getvalue())

    loader=PyPDFLoader(temp_pdf)
    documents=loader.load()
    splitter=RecursiveCharacterTextSplitter(chunk_size=2000,chunk_overlap=200)
    splits=splitter.split_documents(documents)
    vector=Chroma.from_documents(splits,embedding=embedding,persist_directory='./chroma')
    retriever=vector.as_retriever()

    context_system_prompt='''Given a chat history and latest user question, reformulate the question to make it standalone. do not answer,only repharse.'''
    context_prompt=ChatPromptTemplate.from_messages([
        ('system',context_system_prompt),
        MessagesPlaceholder('chat_history'),
        ('human','{input}')
    ])

    hisory_aware_retriever=create_history_aware_retriever(model,retriever,context_prompt)
    system_prompt='''You are an Helpfull ai assistant.
    For Question Answering,
    answer from the provided context only. if unsure, say i dont know context
    {context}'''

    qa_prompt=ChatPromptTemplate.from_messages([
        ('system',system_prompt),
        MessagesPlaceholder('chat_history'),
        ('human','{input}')
    ])

    document_chain=create_stuff_documents_chain(model,qa_prompt)
    retriever_chain=create_retrieval_chain(hisory_aware_retriever,document_chain)

    def get_session_history(session_id):
        if session_id not in st.session_state.store:
            st.session_state.store[session_id]=ChatMessageHistory()
        return st.session_state.store[session_id]
    
    conversational_rag_chain=RunnableWithMessageHistory(
        retriever_chain,
        get_session_history,
        input_messages_key='input',
        history_messages_key='chat_history',
        output_messages_key='answer'
    )

    user_input=st.text_input('Ask Question about your pdf:')

    if user_input:
        session_history=get_session_history(session_id)

        response=conversational_rag_chain.invoke({'input':user_input},config={'configurable':{'session_id':session_id}})

        st.subheader('Assistant answer:')
        st.write(response['answer'])

        with st.expander('chat history'):
            st.write(session_history.messages)

