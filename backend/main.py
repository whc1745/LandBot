import logging
import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

from src.agent import answer_question


logger = logging.getLogger(__name__)
DEFAULT_MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-5-nano")
DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


app = FastAPI(title="Lease Law Agentic RAG")

cors_origins = [
    origin.strip()
    for origin in os.getenv("BACKEND_CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class CaseContext(BaseModel):
    user_type: Optional[str] = Field(default=None, description="상담자 구분")
    contract_type: Optional[str] = Field(default=None, description="계약 유형")
    issue_type: Optional[str] = Field(default=None, description="주요 쟁점")
    region: Optional[str] = Field(default=None, description="지역")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, description="임대차 관련 질문")
    model_name: str = Field(default=DEFAULT_MODEL_NAME, description="응답 생성에 사용할 모델")
    auto_ingest: bool = Field(default=True, description="근거가 부족하면 법령 API에서 자동 색인")
    case_context: Optional[CaseContext] = Field(default=None, description="프론트에서 선택한 사건 정보")


class ChatResponse(BaseModel):
    answer: str
    analysis: Dict[str, Any]
    citations: list[Dict[str, Any]]
    retrieved_count: int


@app.get("/")
async def root():
    return {
        "service": "lease-law-agentic-rag",
        "status": "ok",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    question = request.question.strip()
    context = (
        request.case_context.model_dump(exclude_none=True)
        if request.case_context
        else None
    )

    try:
        return await run_in_threadpool(
            answer_question,
            question,
            request.model_name,
            auto_ingest=request.auto_ingest,
            case_context=context,
        )
    except Exception as exc:
        logger.exception("chat request failed")
        message = str(exc)
        if "api key" in message.lower() or "OPENAI_API_KEY" in message:
            raise HTTPException(
                status_code=503,
                detail="OPENAI_API_KEY 환경변수가 필요합니다.",
            ) from exc

        raise HTTPException(
            status_code=500,
            detail="답변 생성 중 오류가 발생했습니다. 백엔드 로그를 확인해 주세요.",
        ) from exc
