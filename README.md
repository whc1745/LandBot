# 임대차 법령 RAG 챗봇

프론트엔드와 백엔드를 한 폴더에서 관리하도록 정리한 로컬 개발용 프로젝트입니다.

```text
lease-law-chatbot/
  frontend/  Vite + React 챗봇 UI
  backend/   FastAPI + Chroma + OpenAI 기반 법령 RAG API
```

## 실행 준비

### 백엔드

```powershell
cd C:\Users\USER\Desktop\codex\lease-law-chatbot\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

`.env`에서 `OPENAI_API_KEY`를 설정하세요. 법령 API OC 값이 있으면 `LAW_API_OC`도 함께 설정하면 됩니다.

### 프론트엔드

```powershell
cd C:\Users\USER\Desktop\codex\lease-law-chatbot\frontend
npm install
```

## 로컬 실행

터미널 1:

```powershell
cd C:\Users\USER\Desktop\codex\lease-law-chatbot\backend
.\.venv\Scripts\Activate.ps1
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

터미널 2:

```powershell
cd C:\Users\USER\Desktop\codex\lease-law-chatbot\frontend
npm run dev
```

브라우저에서 `http://127.0.0.1:5173`을 열면 됩니다. 프론트는 `/api/chat` 요청을 Vite 프록시로 백엔드 `http://127.0.0.1:8000/chat`에 전달합니다.

## API

- `GET /health`: 백엔드 상태 확인
- `POST /chat`: 법령 질문 답변 생성

요청 예시:

```json
{
  "question": "주택임대차보호법에서 계약갱신요구권은 언제까지 행사해야 하나요?",
  "auto_ingest": true,
  "case_context": {
    "user_type": "임차인",
    "contract_type": "전세",
    "issue_type": "계약갱신 / 묵시적 갱신",
    "region": "인천"
  }
}
```
