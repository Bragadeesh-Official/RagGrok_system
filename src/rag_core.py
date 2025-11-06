# src/rag_core.py

import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import ChatPromptTemplate


def load_rag_components():
    """
    Loads FAISS, embeddings, retriever, and Ollama model once.
    Returns the full RAG chain ready for queries.
    """
    print("🚀 Initializing RAG system...")

    cwd = os.getcwd()
    index_path = os.path.join(cwd, "indexes/pdf_faiss")

    faiss_index = os.path.join(index_path, "index.faiss")
    faiss_pkl = os.path.join(index_path, "index.pkl")

    if not os.path.exists(faiss_index) or not os.path.exists(faiss_pkl):
        raise FileNotFoundError("❌ FAISS index or metadata file missing.")

    print("✅ Loading embeddings and FAISS index...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = Ollama(model="llama3")

    prompt = ChatPromptTemplate.from_template("""
    You are a helpful assistant. Use the following context to answer the question:
    {context}
    Question: {input}
    """)

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

    print("✅ RAG components ready.")
    return rag_chain


def run_rag_query(rag_chain, query: str):
    """
    Runs a user query through the RAG chain and returns the answer.
    """
    if not query.strip():
        return "⚠️ Question cannot be empty."

    print(f"🧠 Query received: {query}")
    try:
        result = rag_chain.invoke({"input": query})
        return result.get("answer") or result.get("output_text", "⚠️ No response generated.")
    except Exception as e:
        print(f"❌ Error in RAG pipeline: {e}")
        return f"Error: {str(e)}"
