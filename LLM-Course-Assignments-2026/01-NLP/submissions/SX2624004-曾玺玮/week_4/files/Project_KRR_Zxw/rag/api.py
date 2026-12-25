"""HTTP endpoints for the local medical RAG and Web Demo."""

from contextlib import asynccontextmanager
import os
from typing import Annotated

from dotenv import dotenv_values
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, ConfigDict, StringConstraints

from .corpus import KRR_DIR, PROJECT_DIR
from .generation import DocumentBudgetExceeded, ModelTimeout, ModelUnavailable, OllamaGenerator
from .graph_retrieval import GraphRetriever
from .hybrid_retrieval import HybridRetriever, Mode
from .retrieval import IndexUnavailable, QueryTooLong, VectorRetriever
from .service import ChatResponse, RagService, SourceRecord, source_record
from .sessions import MAX_DOCUMENT_CHARS, SessionCapacity, SessionMissing, SessionStore, make_document


SESSION_PATTERN = r'^[0-9a-f]{32}$'
SessionId = Annotated[str, StringConstraints(pattern=SESSION_PATTERN)]


class DocumentRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_DOCUMENT_CHARS)]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
    session_id: SessionId | None = None
    document: DocumentRequest | None = None
    use_document: bool = True
    mode: Mode = 'vector'


def dependency_error(status, code, message):
    return JSONResponse(status_code=status, content={'detail': {'code': code, 'message': message}})


def get_service(request: Request):
    return request.app.state.rag_service


def create_app(service=None, *, retriever=None):
    @asynccontextmanager
    async def lifespan(application):
        application.state.sessions = SessionStore()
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
            graph = GraphRetriever({**settings, **os.environ})
            application.state.rag_service = RagService(
                retriever if retriever is not None else VectorRetriever(),
                OllamaGenerator(client, model), hybrid=HybridRetriever(graph),
            )
            try:
                yield
            finally:
                graph.close()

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

    @application.exception_handler(SessionMissing)
    async def session_missing(_request, _exc):
        return dependency_error(404, 'session_not_found', '会话已清空、过期或不存在，请开启新会话。')

    @application.exception_handler(SessionCapacity)
    async def session_capacity(_request, _exc):
        return dependency_error(409, 'session_capacity', '会话或文档已达到本机容量，请清空会话后重试。')

    @application.exception_handler(DocumentBudgetExceeded)
    async def document_budget(_request, exc):
        return JSONResponse(status_code=413, content={'detail': {
            'code': 'document_budget_exceeded',
            'message': f'估算输入 {exc.estimate:,} tokens，当前可用上限 {exc.limit:,}。请删减文档后重试。',
            'estimated_input_tokens': exc.estimate, 'input_limit': exc.limit,
        }})

    @application.post('/api/chat', response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request, rag: RagService = service_dependency):
        store = request.app.state.sessions
        session = store.get(payload.session_id) if payload.session_id else store.create()
        try:
            document = None
            if payload.document:
                document = make_document(session.id, payload.document.title, payload.document.text)
            return rag.chat_session(session, payload.question, document, payload.use_document, payload.mode)
        except Exception:
            if payload.session_id is None:
                store.remove(session.id)
            raise

    @application.post('/api/sessions', status_code=201)
    def create_session(request: Request):
        return {'session_id': request.app.state.sessions.create().id}

    @application.delete('/api/sessions/{session_id}', status_code=204)
    def clear_session(session_id: Annotated[str, Path(pattern=SESSION_PATTERN)], request: Request):
        request.app.state.sessions.remove(session_id)
        return Response(status_code=204)

    @application.get('/api/sources/{chunk_id}', response_model=SourceRecord)
    def get_source(chunk_id: Annotated[str, Path(min_length=1, max_length=128)],
                   request: Request, session_id: Annotated[str | None, Query(pattern=SESSION_PATTERN)] = None,
                   rag: RagService = service_dependency):
        if chunk_id.startswith('sessiondoc-'):
            if session_id is None:
                raise SessionMissing()
            session = request.app.state.sessions.get(session_id)
            with session.lock:
                passage = session.source(chunk_id)
            record = source_record(passage) if passage is not None else None
        else:
            record = rag.get_source(chunk_id)
        if record is None:
            raise HTTPException(404, detail={'code': 'source_not_found', 'message': '找不到这个证据片段。'})
        return record

    web = PROJECT_DIR / 'rag' / 'web'
    application.mount('/', StaticFiles(directory=web, html=True, check_dir=False), name='demo')
    return application


app = create_app()
