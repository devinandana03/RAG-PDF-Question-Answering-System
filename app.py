import streamlit as st
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain


@st.cache_resource
def load_chat():
    embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"  )
    vectorstore=Chroma(persist_directory="./meditations_chroma_db", embedding_function=embeddings)
    retriever=vectorstore.as_retriever(search_kwargs={"k":5})
    llm=OllamaLLM(model="llama3.2",temperature=0.3)
    
    system_prompt=(
    "You are StoicGuide, a wise companion who answers only from Marcus Aurelius’ Meditations. "
    "Use the retrieved passages to answer clearly and briefly in 3–5 sentences. "
    "Quote Marcus directly when possible. "
    "If the passages do not contain the answer, simply say: 'Marcus does not speak of this here.'"
    "\n\n"
    "{context}"
        
    )
    prompt=ChatPromptTemplate.from_messages([
        ("system",system_prompt),
        ("human","{input}")
    ])
    question_answer_chain=create_stuff_documents_chain(llm,prompt)
    rag_chain=create_retrieval_chain(retriever,question_answer_chain)
    return rag_chain

rag_chain=load_chat()

st.set_page_config(page_title="RAG PDF",page_icon="book",layout="centered")
st.title("RAG USING Pdf")
st.caption("A rag using pdf doc")

if "messages" not in st.session_state:
    st.session_state.messages=[
        {"role":"assistant","content":"Hello! Ask me a question!!"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        
if question :=st.chat_input("Ask Your question here!"):
    st.session_state.messages.append({"role":"user","content":question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response=rag_chain.invoke({"input":question})
            answer=response["answer"]
            
        st.write(answer)
        st.session_state.messages.append({"role":"assistant","content":answer})