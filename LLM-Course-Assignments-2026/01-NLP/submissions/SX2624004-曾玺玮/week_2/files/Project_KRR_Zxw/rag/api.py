"""HTTP endpoints for the local vector RAG."""

from contextlib import asynccontextmanager
import os
from typing import Annotated

from dotenv import dotenv_values
from fastapi import Depends, FastAPI, HTTPException, Path, Request
from fastapi.responses import JSONResponse
import httpx
from pydantic import BaseModel, ConfigDict, StringConstraints

from .corpus import KRR_DIR
from .generation import ModelTimeout, ModelUnavailable, OllamaGenerator
from .retrieval import IndexUnavailable, QueryTooLong, VectorRetriever
from .service import ChatResponse, RagService, SourceRecord
class ChatRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


def dependency_error(status, code, message):
    return JSONResponse(status_code=status, content={'detail': {'code': code, 'message': message}})


def get_service(request: Request):
    return request.app.state.rag_service


def create_app(service=None):
    @asynccontextmanager
    async def lifespan(application):
        if service is not None:
            application.state.rag_service = service
            yield
            return
        settings = dotenv_values(KRR_DIR / '.env')
        base = os.environ.get('KRR_OLLAMA_URL') or settings.get('KRR_OLLAMA_URL') or 'http://127.0.0.1:11434'
        model = (os.environ.get('KRR_OLLAMA_MODEL') or settings.get('KRR_OLLAMA_MODEL')
                 or 'qwen3:4b-instruct-2507-q4_K_M')
        timeout = float(os.environ.get('KRR_LLM_TIMEOUT') or settings.get('KRR_LLM_TIMEOUT') or 300)
        with httpx.Client(base_url=base, timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
                          trust_env=False) as client:
            application.state.rag_service = RagService(VectorRetriever(), OllamaGenerator(client, model))
            yield

    application = FastAPI(title='KRR 医疗知识问答', lifespan=lifespan)
    service_dependency = Depends(get_service)

    @application.exception_handler(IndexUnavailable)
    async def index_unavailable(_request, _exc):
        return dependency_error(503, 'index_unavailable', '向量索引或向量模型暂不可用。')

    @application.exception_handler(ModelUnavailable)
    async def model_unavailable(_request, _exc):
        return dependency_error(503, 'model_unavailable', 'Ollama 模型服务暂不可用。')

    @application.exception_handler(ModelTimeout)
    async def model_timeout(_request, _exc):
        return dependency_error(504, 'model_timeout', 'Ollama 模型服务请求超时。')

    @application.exception_handler(QueryTooLong)
    async def query_too_long(_request, _exc):
        return dependency_error(422, 'question_too_long', '问题超过向量模型的输入长度限制，请缩短后重试。')

    @application.post('/api/chat', response_model=ChatResponse)
    def chat(payload: ChatRequest, rag: RagService = service_dependency):
        return rag.chat(payload.question)

    @application.get('/api/sources/{chunk_id}', response_model=SourceRecord)
    def get_source(chunk_id: Annotated[str, Path(min_length=1, max_length=128)],
                   rag: RagService = service_dependency):
        record = rag.get_source(chunk_id)
        if record is None:
            raise HTTPException(404, detail={'code': 'source_not_found', 'message': '找不到这个证据片段。'})
        return record

    return application


app = create_app()
