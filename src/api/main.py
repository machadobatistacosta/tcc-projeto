"""FastAPI application exposing the corporate AI endpoints.

This module defines the FastAPI server that interacts with the
fine‑tuned language model and the hybrid retrieval system. It
provides endpoints for chat completions, uploading documents into
the RAG system, retrieving analytics metrics and compliance logs.

To run the API locally, execute `uvicorn main:app --reload` inside
this directory. Authentication via JWT is simulated for
demonstration; integrate a proper authentication provider in
production systems.
"""

from __future__ import annotations

from typing import List, Optional

import time
import logging

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class ChatRequest(BaseModel):
    """Request model for chat completion."""
    question: str
    max_tokens: Optional[int] = 256
    temperature: Optional[float] = 0.7


class ChatResponse(BaseModel):
    """Response model for chat completion."""
    answer: str
    context_used: List[str]
    response_time: float
    tokens_used: int


class DocumentUpload(BaseModel):
    """Request model for uploading new documents to the RAG system."""
    title: str
    content: str
    source: str


class ModelManager:
    """Manages the language model and RAG system instances."""
    def __init__(self) -> None:
        self.model: Optional[AutoModelForCausalLM] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self.rag_system = None  # Will be initialised lazily

    async def load_model(self) -> None:
        """Loads the fine‑tuned language model."""
        logger.info("Carregando modelo fine‑tuned…")
        # Lazy import to avoid circular dependency
        self.tokenizer = AutoTokenizer.from_pretrained("./qlora_model")
        self.model = AutoModelForCausalLM.from_pretrained(
            "./qlora_model",
            torch_dtype=torch.float16,
            device_map="auto",
        )
        logger.info("Modelo carregado com sucesso.")

    async def load_rag(self) -> None:
        """Initialises the hybrid retrieval system."""
        logger.info("Inicializando sistema RAG…")
        from rag_system.hybrid_rag import HybridRAGSystem
        self.rag_system = HybridRAGSystem()
        # Note: documents should be indexed externally before querying
        logger.info("Sistema RAG inicializado.")


model_manager = ModelManager()


app = FastAPI(
    title="API de IA Corporativa",
    description="API para chat de IA corporativa com RAG e QLoRA.",
    version="1.0.0",
)

# Allow all origins for demonstration (adjust in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple bearer token security
security = HTTPBearer()


@app.on_event("startup")
async def startup_event() -> None:
    """Initialises the model and RAG system at startup."""
    await model_manager.load_model()
    await model_manager.load_rag()


async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """Verifies JWT token (placeholder implementation)."""
    token = credentials.credentials
    # For demonstration, accept a static token; integrate real
    # validation in production
    if token != "demo_token":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token inválido",
        )
    return token


@app.post("/api/v1/chat/completions", response_model=ChatResponse)
async def chat_completion(request: ChatRequest, token: str = Depends(verify_token)) -> ChatResponse:
    """Handles chat completions using the RAG system and the model."""
    start_time = time.time()
    if model_manager.model is None or model_manager.tokenizer is None:
        raise HTTPException(status_code=500, detail="Modelo não carregado.")
    if model_manager.rag_system is None:
        raise HTTPException(status_code=500, detail="Sistema RAG não inicializado.")
    try:
        # Step 1: Retrieve context documents
        rag_results = model_manager.rag_system.hybrid_search(
            request.question, k=3
        )
        context_texts = [res['text'] for res in rag_results]
        # Step 2: Build prompt combining context and user question
        context = "\n".join(context_texts)
        prompt = f"[CONTEXTO] {context} [PERGUNTA] {request.question} [RESPOSTA]"
        # Step 3: Generate answer using the fine‑tuned model
        inputs = model_manager.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(model_manager.model.device)
        with torch.no_grad():
            outputs = model_manager.model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                do_sample=True,
                pad_token_id=model_manager.tokenizer.eos_token_id,
            )
        # Decode answer and remove context/prompt tags
        response_text = model_manager.tokenizer.decode(
            outputs[0], skip_special_tokens=True
        )
        answer = response_text.split("[RESPOSTA]")[-1].strip() if "[RESPOSTA]" in response_text else response_text
        elapsed = time.time() - start_time
        return ChatResponse(
            answer=answer,
            context_used=context_texts,
            response_time=elapsed,
            tokens_used=len(outputs[0]),
        )
    except Exception as exc:
        logger.error(f"Erro durante chat completion: {exc}")
        raise HTTPException(status_code=500, detail=f"Erro interno: {exc}")


@app.post("/api/v1/documents")
async def upload_document(document: DocumentUpload, token: str = Depends(verify_token)) -> dict:
    """Uploads and indexes a new document into the RAG system."""
    if model_manager.rag_system is None:
        raise HTTPException(status_code=500, detail="Sistema RAG não inicializado.")
    try:
        # Create a document entry and index it
        new_doc = {
            'text': document.content,
            'source': document.source,
            'title': document.title,
        }
        # Note: in this simple implementation we re‑index from scratch
        # by appending to existing documents and indexing again.
        # In production, you would use incremental indexing.
        if model_manager.rag_system.documents:
            # Append and re‑index all documents (naive approach)
            documents = model_manager.rag_system.documents + [new_doc]
        else:
            documents = [new_doc]
        model_manager.rag_system.index_documents(documents)
        return {"message": "Documento indexado com sucesso", "count": len(documents)}
    except Exception as exc:
        logger.error(f"Erro ao indexar documento: {exc}")
        raise HTTPException(status_code=500, detail=f"Erro ao indexar documento: {exc}")


@app.get("/api/v1/analytics")
async def get_analytics(token: str = Depends(verify_token)) -> dict:
    """Returns simple usage analytics (placeholder)."""
    # In a real system, compute metrics from logs or monitoring systems
    return {
        "total_requests": 0,
        "avg_response_time": 0.0,
        "success_rate": 1.0,
        "most_common_topics": [],
    }


@app.get("/api/v1/compliance")
async def get_compliance_logs(token: str = Depends(verify_token)) -> dict:
    """Returns compliance logs (placeholder)."""
    # In a real system, gather audit logs and data usage reports
    return {
        "data_processing_logs": [],
        "user_consents": [],
        "data_retention_status": "compliant",
    }


@app.get("/health")
async def health_check() -> dict:
    """Provides a basic health check for the API."""
    return {
        "status": "ok",
        "model_loaded": model_manager.model is not None,
        "rag_loaded": model_manager.rag_system is not None,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)