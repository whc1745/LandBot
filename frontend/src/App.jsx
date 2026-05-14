import React, { useEffect, useMemo, useRef, useState } from "react";
import "./App.css";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
const CHAT_ENDPOINT = API_BASE_URL ? `${API_BASE_URL}/chat` : "/api/chat";
const REQUEST_TIMEOUT_MS = 120000;

const CASE_LABELS = {
  userType: {
    tenant: "임차인",
    landlord: "임대인",
  },
  contractType: {
    jeonse: "전세",
    monthly: "월세",
    mixed: "반전세",
    commercial: "상가임대차",
  },
  issueType: {
    deposit_return: "보증금 반환",
    renewal: "계약갱신 / 묵시적 갱신",
    termination: "계약 해지",
    arrears: "차임 연체",
    repair: "수선의무 / 하자",
    restoration: "원상복구",
  },
  region: {
    seoul: "서울",
    gyeonggi: "경기",
    incheon: "인천",
    busan: "부산",
    daejeon: "대전",
    etc: "기타",
  },
};

function createMessage(role, text, extra = {}) {
  return {
    id: crypto.randomUUID(),
    role,
    text,
    sources: [],
    createdAt: new Date().toISOString(),
    ...extra,
  };
}

function formatYmd(value) {
  if (!value || value.length !== 8) return value || "";
  return `${value.slice(0, 4)}.${value.slice(4, 6)}.${value.slice(6, 8)}`;
}

function getDocTypeLabel(docType) {
  if (docType === "article") return "조문";
  if (docType === "addendum") return "부칙";
  if (docType === "table") return "별표";
  return "근거";
}

function getSourceTypeLabel(sourceType) {
  if (sourceType === "eflaw") return "현행법령";
  if (sourceType === "admrul") return "행정규칙";
  if (sourceType === "ordin") return "자치법규";
  return "법령정보";
}

function buildCitationTitle(citation) {
  const lawName = citation.law_name || "법령 근거";

  if (citation.doc_type === "article") {
    const article = citation.article_no ? ` 제${citation.article_no}조` : "";
    const title = citation.article_title ? ` ${citation.article_title}` : "";
    return `${lawName}${article}${title}`;
  }

  if (citation.doc_type === "addendum") {
    const no = citation.addendum_no ? ` 제${citation.addendum_no}호` : "";
    const date = citation.addendum_date ? ` (${formatYmd(citation.addendum_date)})` : "";
    return `${lawName} 부칙${no}${date}`;
  }

  if (citation.doc_type === "table") {
    const no = citation.table_no ? ` ${citation.table_no}` : "";
    const title = citation.table_title ? ` ${citation.table_title}` : "";
    return `${lawName} 별표${no}${title}`;
  }

  return lawName;
}

function buildCitationSnippet(citation) {
  const parts = [getDocTypeLabel(citation.doc_type)];

  if (citation.effective_date) {
    parts.push(`시행일 ${formatYmd(citation.effective_date)}`);
  }

  if (Number.isFinite(citation.score)) {
    parts.push(`관련도 ${citation.score.toFixed(2)}`);
  }

  return parts.join(" · ");
}

function normalizeSources(citations) {
  if (!Array.isArray(citations)) return [];

  return citations.map((citation, index) => ({
    id: citation.id || `E${index + 1}`,
    title: buildCitationTitle(citation),
    url: citation.source_url || "https://www.law.go.kr/",
    snippet: buildCitationSnippet(citation),
    sourceType: getSourceTypeLabel(citation.source_type),
  }));
}

function labelCaseInfo(caseInfo) {
  return {
    user_type: CASE_LABELS.userType[caseInfo.userType],
    contract_type: CASE_LABELS.contractType[caseInfo.contractType],
    issue_type: CASE_LABELS.issueType[caseInfo.issueType],
    region: CASE_LABELS.region[caseInfo.region],
  };
}

export default function App() {
  const [messages, setMessages] = useState([
    createMessage(
      "assistant",
      "안녕하세요. 임대차 법령 질문을 남겨 주세요. 답변은 백엔드 RAG 검색 결과와 함께 출처를 표시합니다."
    ),
  ]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [activeSourceMessageId, setActiveSourceMessageId] = useState(null);
  const [error, setError] = useState("");
  const [caseInfo, setCaseInfo] = useState({
    userType: "tenant",
    contractType: "jeonse",
    issueType: "deposit_return",
    region: "incheon",
  });

  const messagesRef = useRef(null);
  const textareaRef = useRef(null);

  const suggestionChips = useMemo(
    () => [
      "주택임대차보호법에서 계약갱신요구권은 언제까지 행사해야 하나요?",
      "묵시적 갱신 상태에서 임차인이 해지 통보하면 언제 효력이 생기나요?",
      "전세 계약 종료 후 보증금을 돌려받지 못하면 어떤 절차가 있나요?",
      "월세를 두 달 연체하면 임대인이 바로 계약을 해지할 수 있나요?",
      "상가건물 임대차에서 갱신요구권 제한 사유는 무엇인가요?",
      "원상복구 비용은 임차인이 어디까지 부담하나요?",
    ],
    []
  );

  const activeSourceMessage = messages.find(
    (message) => message.id === activeSourceMessageId
  );

  useEffect(() => {
    if (!messagesRef.current) return;
    messagesRef.current.scrollTop = messagesRef.current.scrollHeight;
  }, [messages, isLoading, activeSourceMessageId]);

  useEffect(() => {
    if (!textareaRef.current) return;
    textareaRef.current.style.height = "0px";
    textareaRef.current.style.height = `${Math.min(
      textareaRef.current.scrollHeight,
      160
    )}px`;
  }, [input]);

  const handleCaseInfoChange = (key, value) => {
    setCaseInfo((prev) => ({ ...prev, [key]: value }));
  };

  const handleSuggestionClick = (text) => {
    setInput(text);
    textareaRef.current?.focus();
  };

  const askBackend = async (question) => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const response = await fetch(CHAT_ENDPOINT, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question,
          auto_ingest: true,
          case_context: labelCaseInfo(caseInfo),
        }),
        signal: controller.signal,
      });

      const payload = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(payload.detail || "백엔드 응답을 받지 못했습니다.");
      }

      return payload;
    } catch (err) {
      if (err.name === "AbortError") {
        throw new Error("응답 시간이 길어져 요청을 중단했습니다. 잠시 후 다시 시도해 주세요.");
      }
      throw err;
    } finally {
      window.clearTimeout(timer);
    }
  };

  const handleSubmit = async (e) => {
    e?.preventDefault?.();
    const question = input.trim();
    if (!question || isLoading) return;

    setError("");
    setInput("");
    setIsLoading(true);

    const userMessage = createMessage("user", question);
    const assistantPlaceholder = createMessage("assistant", "", {
      isStreaming: true,
    });

    setMessages((prev) => [...prev, userMessage, assistantPlaceholder]);

    try {
      const data = await askBackend(question);
      const answerText =
        data.answer || "답변을 생성하지 못했습니다. 질문을 조금 더 구체적으로 입력해 주세요.";
      const sources = normalizeSources(data.citations);

      setMessages((prev) =>
        prev.map((message) =>
          message.id === assistantPlaceholder.id
            ? {
                ...message,
                text: answerText,
                sources,
                retrievedCount: data.retrieved_count || 0,
                isStreaming: false,
              }
            : message
        )
      );

      setActiveSourceMessageId(sources.length > 0 ? assistantPlaceholder.id : null);
    } catch (err) {
      const errorMessage =
        err.message || "일시적인 오류가 발생했습니다. 백엔드 실행 상태를 확인해 주세요.";

      setError(errorMessage);
      setMessages((prev) =>
        prev.map((message) =>
          message.id === assistantPlaceholder.id
            ? {
                ...message,
                text: errorMessage,
                sources: [],
                isStreaming: false,
                isError: true,
              }
            : message
        )
      );
    } finally {
      setIsLoading(false);
    }
  };

  const renderMessageText = (text) =>
    text.split("\n").map((line, idx) => (
      <React.Fragment key={`${line}-${idx}`}>
        {line}
        {idx < text.split("\n").length - 1 && <br />}
      </React.Fragment>
    ));

  return (
    <div className="app">
      <aside className="sidebar" aria-label="상담 조건">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            法
          </div>
          <div>
            <h1>임대차 법령 챗봇</h1>
            <p>법령 질문 · RAG 답변 · 출처 확인</p>
          </div>
        </div>

        <section className="panel">
          <h2>사건 정보</h2>

          <label>상담자 구분</label>
          <div className="segmented">
            <button
              type="button"
              className={caseInfo.userType === "tenant" ? "active" : ""}
              onClick={() => handleCaseInfoChange("userType", "tenant")}
            >
              임차인
            </button>
            <button
              type="button"
              className={caseInfo.userType === "landlord" ? "active" : ""}
              onClick={() => handleCaseInfoChange("userType", "landlord")}
            >
              임대인
            </button>
          </div>

          <label htmlFor="contractType">계약 유형</label>
          <select
            id="contractType"
            value={caseInfo.contractType}
            onChange={(e) => handleCaseInfoChange("contractType", e.target.value)}
          >
            <option value="jeonse">전세</option>
            <option value="monthly">월세</option>
            <option value="mixed">반전세</option>
            <option value="commercial">상가임대차</option>
          </select>

          <label htmlFor="issueType">주요 쟁점</label>
          <select
            id="issueType"
            value={caseInfo.issueType}
            onChange={(e) => handleCaseInfoChange("issueType", e.target.value)}
          >
            <option value="deposit_return">보증금 반환</option>
            <option value="renewal">계약갱신 / 묵시적 갱신</option>
            <option value="termination">계약 해지</option>
            <option value="arrears">차임 연체</option>
            <option value="repair">수선의무 / 하자</option>
            <option value="restoration">원상복구</option>
          </select>

          <label htmlFor="region">지역</label>
          <select
            id="region"
            value={caseInfo.region}
            onChange={(e) => handleCaseInfoChange("region", e.target.value)}
          >
            <option value="seoul">서울</option>
            <option value="gyeonggi">경기</option>
            <option value="incheon">인천</option>
            <option value="busan">부산</option>
            <option value="daejeon">대전</option>
            <option value="etc">기타</option>
          </select>
        </section>

        <section className="panel">
          <h2>추천 질문</h2>
          <div className="chips">
            {suggestionChips.map((chip) => (
              <button type="button" key={chip} onClick={() => handleSuggestionClick(chip)}>
                {chip}
              </button>
            ))}
          </div>
        </section>

        <section className="notice">
          <strong>안내</strong>
          <span>답변은 일반 법률정보이며, 사건 판단에는 계약서와 실제 사실관계 검토가 필요합니다.</span>
        </section>
      </aside>

      <main className="workspace">
        <header className="topbar">
          <div>
            <h2>법령 질문</h2>
            <p>백엔드 RAG 검색 결과를 기준으로 답변과 출처를 함께 표시합니다.</p>
          </div>
          <span className={`status ${isLoading ? "loading" : ""}`}>
            {isLoading ? "답변 생성 중" : "준비 완료"}
          </span>
        </header>

        <div className="chat-layout">
          <section className="chat-panel" aria-label="대화">
            <div ref={messagesRef} className="messages" role="log" aria-live="polite">
              {messages.map((message) => {
                const isUser = message.role === "user";
                return (
                  <div
                    key={message.id}
                    className={`message-row ${isUser ? "from-user" : "from-assistant"}`}
                  >
                    <article className={`message ${isUser ? "user" : ""} ${message.isError ? "error" : ""}`}>
                      <div className="message-meta">
                        <span>{isUser ? "나" : "임대차 AI"}</span>
                        <span>{new Date(message.createdAt).toLocaleTimeString("ko-KR", {
                          hour: "2-digit",
                          minute: "2-digit",
                        })}</span>
                      </div>

                      <div className="message-text">
                        {message.text ? (
                          renderMessageText(message.text)
                        ) : (
                          <span className="loading-text">근거를 검색하고 답변을 작성하고 있습니다...</span>
                        )}
                      </div>

                      {!isUser && message.sources?.length > 0 && (
                        <button
                          type="button"
                          className="source-button"
                          onClick={() =>
                            setActiveSourceMessageId((prev) =>
                              prev === message.id ? null : message.id
                            )
                          }
                        >
                          출처 {message.sources.length}건 보기
                        </button>
                      )}
                    </article>
                  </div>
                );
              })}
            </div>

            <form className="composer" onSubmit={handleSubmit}>
              {error ? <div className="error-line">{error}</div> : null}
              <textarea
                ref={textareaRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleSubmit(e);
                  }
                }}
                placeholder="예: 주택임대차보호법에서 계약갱신요구권은 언제까지 행사해야 하나요?"
                rows={1}
                disabled={isLoading}
              />
              <div className="composer-footer">
                <span>Enter 전송 · Shift+Enter 줄바꿈</span>
                <button type="submit" disabled={!input.trim() || isLoading}>
                  보내기
                </button>
              </div>
            </form>
          </section>

          <aside className="sources-panel" aria-label="출처">
            <div className="sources-header">
              <h2>출처</h2>
              <span>{activeSourceMessage?.sources?.length || 0}건</span>
            </div>

            {activeSourceMessage?.sources?.length ? (
              <div className="source-list">
                {activeSourceMessage.sources.map((source) => (
                  <a
                    key={source.id}
                    className="source-card"
                    href={source.url}
                    target="_blank"
                    rel="noreferrer"
                  >
                    <span className="source-id">{source.id}</span>
                    <span className="source-body">
                      <strong>{source.title}</strong>
                      <small>{source.snippet}</small>
                      <em>{source.sourceType}</em>
                    </span>
                  </a>
                ))}
              </div>
            ) : (
              <div className="empty-source">
                답변을 선택하면 검색된 법령 조문, 부칙, 별표 출처가 표시됩니다.
              </div>
            )}
          </aside>
        </div>
      </main>
    </div>
  );
}
