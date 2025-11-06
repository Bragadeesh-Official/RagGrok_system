# src/rag_api.py

from fastapi import FastAPI
from pydantic import BaseModel
from src.rag_core import load_rag_components, run_rag_query

app = FastAPI(title="RAG + Ollama API")

print("🔧 Loading RAG components...")
rag_chain = load_rag_components()
print("✅ RAG system initialized!")


class QueryRequest(BaseModel):
    question: str


@app.get("/")
def root():
    return {"message": "🚀 RAG + Ollama API is live!"}


@app.post("/api/query")
async def query_api(request: QueryRequest):
    """
    Endpoint: /api/query
    Accepts JSON: { "question": "your query" }
    Returns: { "question": ..., "answer": ... }
    """
    question = request.question
    print(f"📩 Incoming question: {question}")
    answer = run_rag_query(rag_chain, question)
    return {"question": question, "answer": answer}
