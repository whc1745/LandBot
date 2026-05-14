import os
import json
import hashlib
import requests
from dotenv import load_dotenv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Literal

from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_chroma import Chroma


load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
CHROMA_PATH = os.getenv("CHROMA_PATH", str(BASE_DIR / "chroma_db"))
CACHE_PATH = os.getenv("EMBEDDING_CACHE_PATH", str(BASE_DIR / "cache"))
COLLECTION_NAME = "rag_collection"
OC = os.getenv("LAW_API_OC", "whcksgml1745")

LAW_SEARCH_URL = "http://www.law.go.kr/DRF/lawSearch.do"
LAW_SERVICE_URL = "http://www.law.go.kr/DRF/lawService.do"


@dataclass(frozen=True)
class SourceConfig:
    source_type: str
    search_target: str
    service_target: str
    search_root: str
    item_key: str
    id_keys: Tuple[str, ...]
    title_keys: Tuple[str, ...]
    extra_search_params: Optional[Dict[str, Any]] = None


SOURCE_CONFIGS: Dict[str, SourceConfig] = {
    "eflaw": SourceConfig(
        source_type="eflaw",
        search_target="eflaw",
        service_target="eflaw",
        search_root="LawSearch",
        item_key="law",
        id_keys=("법령ID", "ID"),
        title_keys=("법령명한글", "법령명"),
        extra_search_params={"nw": 3, "sort": "efdes"},
    ),
    "admrul": SourceConfig(
        source_type="admrul",
        search_target="admrul",
        service_target="admrul",
        search_root="AdmRulSearch",
        item_key="admrul",
        id_keys=("행정규칙ID", "ID"),
        title_keys=("행정규칙명",),
        extra_search_params={"sort": "date"},
    ),
    "ordin": SourceConfig(
        source_type="ordin",
        search_target="ordin",
        service_target="ordin",
        search_root="OrdinSearch",
        item_key="ordin",
        id_keys=("자치법규ID", "ID"),
        title_keys=("자치법규명",),
        extra_search_params={"sort": "date"},
    ),
}


class LawApiClient:
    def __init__(self, oc: str, timeout: int = 20):
        self.oc = oc
        self.timeout = timeout

    def _request_json(self, url: str, params: Dict[str, Any]) -> Dict[str, Any]:
        res = requests.get(url, params=params, timeout=self.timeout)
        res.raise_for_status()
        return res.json()

    def search(self, config: SourceConfig, query: str, display: int = 100) -> Dict[str, Any]:
        params = {
            "OC": self.oc,
            "target": config.search_target,
            "type": "json",
            "search": 1,
            "query": query,
            "display": display,
        }
        if config.extra_search_params:
            params.update(config.extra_search_params)
        return self._request_json(LAW_SEARCH_URL, params)

    def detail(self, config: SourceConfig, item_id: str) -> Dict[str, Any]:
        params = {
            "OC": self.oc,
            "target": config.service_target,
            "type": "json",
            "ID": item_id,
        }
        return self._request_json(LAW_SERVICE_URL, params)


class ChromaLawRepository:
    def __init__(
        self,
        chroma_path: str,
        cache_path: str,
        collection_name: str,
        embedding_model: str = "text-embedding-3-small",
    ):
        self.embedding_model = embedding_model
        self._embedder = self._build_embedder(cache_path)
        self._db = self._build_vectorstore(chroma_path, collection_name)

    def _build_embedder(self, cache_path: str):
        underlying_embeddings = OpenAIEmbeddings(model=self.embedding_model)
        store = LocalFileStore(cache_path)
        return CacheBackedEmbeddings.from_bytes_store(
            underlying_embeddings,
            store,
            namespace=underlying_embeddings.model,
        )

    def _build_vectorstore(self, chroma_path: str, collection_name: str):
        return Chroma(
            collection_name=collection_name,
            embedding_function=self._embedder,
            persist_directory=chroma_path,
            collection_metadata={"hnsw:space": "cosine"},
        )

    @property
    def db(self) -> Chroma:
        return self._db

    def add_documents_if_absent(self, docs: List[Document], ids: List[str]) -> Tuple[int, int]:
        existing = self._db.get(ids=ids) if ids else {"ids": []}
        existing_ids = set(existing.get("ids", []))

        new_docs, new_ids = [], []
        for doc, doc_id in zip(docs, ids):
            if doc_id not in existing_ids:
                new_docs.append(doc)
                new_ids.append(doc_id)

        if new_docs:
            self._db.add_documents(documents=new_docs, ids=new_ids)

        return len(new_docs), len(ids) - len(new_docs)

    def similarity_search(self, query: str, k: int = 5, filter: Optional[Dict[str, Any]] = None) -> List[Document]:
        return self._db.similarity_search(query, k=k, filter=filter)

    def similarity_search_with_scores(
        self,
        query: str,
        k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, Optional[float]]]:
        try:
            results = self._db.similarity_search_with_relevance_scores(query, k=k, filter=filter)
            return [(doc, float(score)) for doc, score in results]
        except Exception:
            return [(doc, None) for doc in self.similarity_search(query=query, k=k, filter=filter)]


class LawDocumentBuilder:
    @staticmethod
    def _ensure_list(value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        return [value]

    @staticmethod
    def _clean_text(text: Any) -> str:
        if text is None:
            return ""
        return str(text).strip()

    @staticmethod
    def _flatten_text_lines(value: Any) -> List[str]:
        lines = []

        def walk(v):
            if v is None:
                return
            if isinstance(v, str):
                s = v.strip()
                if s:
                    lines.append(s)
            elif isinstance(v, list):
                for x in v:
                    walk(x)
            elif isinstance(v, dict):
                for x in v.values():
                    walk(x)

        walk(value)
        return lines

    @staticmethod
    def _render_hos(hos: Any) -> List[str]:
        result = []
        for ho in LawDocumentBuilder._ensure_list(hos):
            if not isinstance(ho, dict):
                continue
            ho_num = LawDocumentBuilder._clean_text(ho.get("호번호"))
            ho_content = LawDocumentBuilder._clean_text(ho.get("호내용"))
            line = f"{ho_num} {ho_content}".strip()
            if line:
                result.append(line)
            for mok_line in LawDocumentBuilder._render_moks(ho.get("목")):
                result.append(f"    {mok_line}")
        return result

    @staticmethod
    def _render_moks(moks: Any) -> List[str]:
        result = []
        for mok in LawDocumentBuilder._ensure_list(moks):
            if not isinstance(mok, dict):
                continue
            mok_num = LawDocumentBuilder._clean_text(mok.get("목번호"))
            mok_content = LawDocumentBuilder._clean_text(mok.get("목내용"))
            line = f"{mok_num} {mok_content}".strip()
            if line:
                result.append(line)
        return result

    @staticmethod
    def _render_hangs(hangs: Any) -> List[str]:
        result = []
        for hang in LawDocumentBuilder._ensure_list(hangs):
            if not isinstance(hang, dict):
                continue
            hang_num = LawDocumentBuilder._clean_text(hang.get("항번호"))
            hang_content = LawDocumentBuilder._clean_text(hang.get("항내용"))
            hang_line = f"{hang_num} {hang_content}".strip()
            if hang_line:
                result.append(hang_line)
            for ho_line in LawDocumentBuilder._render_hos(hang.get("호")):
                result.append(f"  {ho_line}")
        return result

    @staticmethod
    def _law_meta(law_root: Dict[str, Any], source_type: str) -> Dict[str, str]:
        basic_info = law_root.get("기본정보", {})
        return {
            "source_type": source_type,
            "law_id": LawDocumentBuilder._clean_text(
                basic_info.get("법령ID") or law_root.get("법령키") or "unknown_law_id"
            ),
            "law_name": LawDocumentBuilder._clean_text(
                basic_info.get("법령명_한글") or basic_info.get("법령명") or "unknown_law"
            ),
            "law_type": LawDocumentBuilder._clean_text(
                basic_info.get("법종구분", {}).get("content")
            ),
            "promulgation_no": LawDocumentBuilder._clean_text(basic_info.get("공포번호")),
            "effective_date": LawDocumentBuilder._clean_text(basic_info.get("시행일자")),
            "promulgation_date": LawDocumentBuilder._clean_text(basic_info.get("공포일자")),
        }

    @staticmethod
    def _stable_id(prefix: str, source_type: str, law_id: str, unit_key: str, content: str) -> str:
        seed = f"{prefix}:{source_type}:{law_id}:{unit_key}:{content}"
        return hashlib.sha256(seed.encode("utf-8")).hexdigest()

    @staticmethod
    def build_article_documents(detail_json: Dict[str, Any], source_type: str) -> Tuple[List[Document], List[str]]:
        law_root = detail_json.get("법령", {})
        law_meta = LawDocumentBuilder._law_meta(law_root, source_type)
        articles = law_root.get("조문", {}).get("조문단위", [])

        docs, ids = [], []
        for article in LawDocumentBuilder._ensure_list(articles):
            if not isinstance(article, dict):
                continue
            if article.get("조문여부") != "조문":
                continue

            article_no = LawDocumentBuilder._clean_text(article.get("조문번호"))
            article_branch_no = LawDocumentBuilder._clean_text(article.get("조문가지번호"))
            article_key = LawDocumentBuilder._clean_text(article.get("조문키"))
            article_title = LawDocumentBuilder._clean_text(article.get("조문제목"))
            article_header = LawDocumentBuilder._clean_text(article.get("조문내용"))
            article_ref = LawDocumentBuilder._clean_text(article.get("조문참고자료"))
            article_effective_date = LawDocumentBuilder._clean_text(article.get("조문시행일자"))
            article_revision_type = LawDocumentBuilder._clean_text(article.get("조문제개정유형"))

            text_lines = []
            if law_meta["law_name"]:
                text_lines.append(f"법령명: {law_meta['law_name']}")
            if article_header:
                text_lines.append(article_header)
            elif article_no:
                title_part = f"({article_title})" if article_title else ""
                text_lines.append(f"제{article_no}조{title_part}".strip())
            if article_ref:
                text_lines.append(article_ref)

            text_lines.extend(LawDocumentBuilder._render_hangs(article.get("항")))
            if not article.get("항"):
                text_lines.extend(LawDocumentBuilder._render_hos(article.get("호")))

            if len(text_lines) <= 2:
                fallback_lines = LawDocumentBuilder._flatten_text_lines(article)
                seen = set(text_lines)
                for line in fallback_lines:
                    if line not in seen:
                        text_lines.append(line)
                        seen.add(line)

            page_content = "\n".join([line for line in text_lines if line]).strip()
            if not page_content:
                continue

            metadata = {
                **law_meta,
                "doc_type": "article",
                "article_no": article_no,
                "article_branch_no": article_branch_no,
                "article_key": article_key,
                "article_title": article_title,
                "article_header": article_header,
                "article_effective_date": article_effective_date,
                "article_revision_type": article_revision_type,
            }

            doc_id = LawDocumentBuilder._stable_id(
                prefix="article",
                source_type=source_type,
                law_id=law_meta["law_id"],
                unit_key=article_key or article_no,
                content=page_content,
            )
            docs.append(Document(page_content=page_content, metadata=metadata))
            ids.append(doc_id)

        return docs, ids

    @staticmethod
    def build_addendum_documents(detail_json: Dict[str, Any], source_type: str) -> Tuple[List[Document], List[str]]:
        law_root = detail_json.get("법령", {})
        law_meta = LawDocumentBuilder._law_meta(law_root, source_type)
        addenda = law_root.get("부칙", {}).get("부칙단위", [])

        docs, ids = [], []
        for addendum in LawDocumentBuilder._ensure_list(addenda):
            if not isinstance(addendum, dict):
                continue

            addendum_key = LawDocumentBuilder._clean_text(addendum.get("부칙키"))
            addendum_no = LawDocumentBuilder._clean_text(addendum.get("부칙공포번호"))
            addendum_date = LawDocumentBuilder._clean_text(addendum.get("부칙공포일자"))
            content_lines = LawDocumentBuilder._flatten_text_lines(addendum.get("부칙내용"))

            text_lines = []
            if law_meta["law_name"]:
                text_lines.append(f"법령명: {law_meta['law_name']}")
            if addendum_no or addendum_date:
                text_lines.append(f"부칙 공포번호: {addendum_no} / 공포일자: {addendum_date}")
            text_lines.extend(content_lines)

            page_content = "\n".join([line for line in text_lines if line]).strip()
            if not page_content:
                continue

            metadata = {
                **law_meta,
                "doc_type": "addendum",
                "addendum_key": addendum_key,
                "addendum_no": addendum_no,
                "addendum_date": addendum_date,
            }

            doc_id = LawDocumentBuilder._stable_id(
                prefix="addendum",
                source_type=source_type,
                law_id=law_meta["law_id"],
                unit_key=addendum_key or f"{addendum_no}:{addendum_date}",
                content=page_content,
            )
            docs.append(Document(page_content=page_content, metadata=metadata))
            ids.append(doc_id)

        return docs, ids

    @staticmethod
    def build_table_documents(detail_json: Dict[str, Any], source_type: str) -> Tuple[List[Document], List[str]]:
        law_root = detail_json.get("법령", {})
        law_meta = LawDocumentBuilder._law_meta(law_root, source_type)
        tables = law_root.get("별표", {}).get("별표단위", [])

        docs, ids = [], []
        for table in LawDocumentBuilder._ensure_list(tables):
            if not isinstance(table, dict):
                continue

            table_key = LawDocumentBuilder._clean_text(table.get("별표키"))
            table_no = LawDocumentBuilder._clean_text(table.get("별표번호"))
            table_title = LawDocumentBuilder._clean_text(
                table.get("별표제목문자열") or table.get("별표제목")
            )
            table_type = LawDocumentBuilder._clean_text(table.get("별표구분"))
            table_effective_date = LawDocumentBuilder._clean_text(table.get("별표시행일자"))
            content_lines = LawDocumentBuilder._flatten_text_lines(table.get("별표내용"))

            text_lines = []
            if law_meta["law_name"]:
                text_lines.append(f"법령명: {law_meta['law_name']}")
            if table_title:
                text_lines.append(f"{table_type or '별표'} {table_no} {table_title}".strip())
            text_lines.extend(content_lines)

            page_content = "\n".join([line for line in text_lines if line]).strip()
            if not page_content:
                continue

            metadata = {
                **law_meta,
                "doc_type": "table",
                "table_key": table_key,
                "table_no": table_no,
                "table_title": table_title,
                "table_type": table_type,
                "table_effective_date": table_effective_date,
            }

            doc_id = LawDocumentBuilder._stable_id(
                prefix="table",
                source_type=source_type,
                law_id=law_meta["law_id"],
                unit_key=table_key or table_no,
                content=page_content,
            )
            docs.append(Document(page_content=page_content, metadata=metadata))
            ids.append(doc_id)

        return docs, ids

    @staticmethod
    def build_documents(detail_json: Dict[str, Any], source_type: str) -> Tuple[List[Document], List[str]]:
        article_docs, article_ids = LawDocumentBuilder.build_article_documents(detail_json, source_type)
        addendum_docs, addendum_ids = LawDocumentBuilder.build_addendum_documents(detail_json, source_type)
        table_docs, table_ids = LawDocumentBuilder.build_table_documents(detail_json, source_type)
        return article_docs + addendum_docs + table_docs, article_ids + addendum_ids + table_ids


class LawVectorIndexer:
    def __init__(self, api_client: LawApiClient, repository: ChromaLawRepository):
        self.api_client = api_client
        self.repository = repository

    @staticmethod
    def _normalize_to_list(value: Any) -> List[Dict[str, Any]]:
        if not value:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            return [value]
        return []

    def _extract_items(self, config: SourceConfig, search_json: Dict[str, Any]) -> List[Dict[str, Any]]:
        root = search_json.get(config.search_root, {})
        return self._normalize_to_list(root.get(config.item_key, []))

    @staticmethod
    def _first_non_empty(item: Dict[str, Any], keys: Tuple[str, ...], default: Optional[str] = None) -> Optional[str]:
        for key in keys:
            value = item.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
        return default

    def ingest(self, source_type: str, query: str, display: int = 100) -> Chroma:
        config = SOURCE_CONFIGS[source_type]
        search_json = self.api_client.search(config=config, query=query, display=display)
        items = self._extract_items(config, search_json)

        if not items:
            print(f"[{source_type}] 검색 결과 없음")
            return self.repository.db

        total_added = 0
        total_skipped = 0

        for item in items:
            item_id = self._first_non_empty(item, config.id_keys)
            title = self._first_non_empty(item, config.title_keys, default="unknown")
            if not item_id:
                continue

            try:
                detail_json = self.api_client.detail(config=config, item_id=item_id)
                docs, ids = LawDocumentBuilder.build_documents(detail_json=detail_json, source_type=source_type)
                added, skipped = self.repository.add_documents_if_absent(docs, ids)
                total_added += added
                total_skipped += skipped
                print(f"[{source_type}] {title}: 추가 {added} / 중복 스킵 {skipped}")
            except Exception as e:
                print(f"[{source_type}] {title}: 오류 - {e}")

        print(f"[{source_type}] 총 추가 {total_added}, 총 중복 스킵 {total_skipped}")
        return self.repository.db


class LawSearchInput(BaseModel):
    query: str = Field(description="법률 검색 질의")
    mode: Literal["article", "addendum", "table", "hybrid"] = Field(
        default="hybrid",
        description="article=조문 위주, addendum=부칙 위주, table=별표 위주, hybrid=모두"
    )
    source_type: Optional[Literal["eflaw", "admrul", "ordin"]] = Field(
        default=None,
        description="검색 대상 소스"
    )
    law_name: Optional[str] = Field(default=None, description="특정 법령명 제한")
    k: int = Field(default=5, description="검색할 문서 수")
    min_score: Optional[float] = Field(default=None, description="최소 관련도 점수")


_repository = None
_indexer = None


def get_repository() -> ChromaLawRepository:
    global _repository
    if _repository is None:
        _repository = ChromaLawRepository(
            chroma_path=CHROMA_PATH,
            cache_path=CACHE_PATH,
            collection_name=COLLECTION_NAME,
        )
    return _repository


def get_indexer() -> LawVectorIndexer:
    global _indexer
    if _indexer is None:
        _indexer = LawVectorIndexer(
            api_client=LawApiClient(oc=OC),
            repository=get_repository(),
        )
    return _indexer


def _build_filter(
    source_type: Optional[str] = None,
    law_name: Optional[str] = None,
    doc_type: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    conditions = []
    if source_type:
        conditions.append({"source_type": source_type})
    if law_name:
        conditions.append({"law_name": law_name})
    if doc_type:
        conditions.append({"doc_type": doc_type})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _dedupe_scored_docs(
    docs: List[Tuple[Document, Optional[float]]],
) -> List[Tuple[Document, Optional[float]]]:
    seen = set()
    result = []
    for doc, score in docs:
        key = (
            doc.metadata.get("source_type"),
            doc.metadata.get("law_id"),
            doc.metadata.get("doc_type"),
            doc.metadata.get("article_key")
            or doc.metadata.get("addendum_key")
            or doc.metadata.get("table_key")
            or hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest(),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append((doc, score))
    return result


def search_law_documents(
    query: str,
    mode: str = "hybrid",
    source_type: Optional[str] = None,
    law_name: Optional[str] = None,
    k: int = 5,
    min_score: Optional[float] = None,
) -> List[Tuple[Document, Optional[float]]]:
    repo = get_repository()

    def search_doc_type(doc_type: str, limit: int) -> List[Tuple[Document, Optional[float]]]:
        return repo.similarity_search_with_scores(
            query=query,
            k=limit,
            filter=_build_filter(source_type=source_type, law_name=law_name, doc_type=doc_type),
        )

    if mode in {"article", "addendum", "table"}:
        docs = search_doc_type(mode, k)
    else:
        article_k = max(1, k - 3)
        addendum_k = max(1, min(2, k))
        table_k = max(1, min(2, k))
        docs = (
            search_doc_type("article", article_k)
            + search_doc_type("addendum", addendum_k)
            + search_doc_type("table", table_k)
        )

    if min_score is not None:
        docs = [(doc, score) for doc, score in docs if score is None or score >= min_score]

    docs = _dedupe_scored_docs(docs)
    return sorted(docs, key=lambda item: item[1] if item[1] is not None else -1, reverse=True)[:k]


@tool(response_format="content_and_artifact", args_schema=LawSearchInput)
def law_search_tool(
    query: str,
    mode: str = "hybrid",
    source_type: Optional[str] = None,
    law_name: Optional[str] = None,
    k: int = 5,
    min_score: Optional[float] = None,
):
    """Chroma DB에 저장된 대한민국 법령/행정규칙/자치법규 조문, 부칙, 별표를 검색한다."""
    scored_docs = search_law_documents(
        query=query,
        mode=mode,
        source_type=source_type,
        law_name=law_name,
        k=k,
        min_score=min_score,
    )

    serialized = "\n\n".join(
        f"[문서 {i+1}]\n"
        f"score={score if score is not None else 'unknown'}\n"
        f"metadata={json.dumps(doc.metadata, ensure_ascii=False)}\n"
        f"content={doc.page_content}"
        for i, (doc, score) in enumerate(scored_docs)
    ) if scored_docs else "검색 결과가 없습니다."

    return serialized, [doc for doc, _ in scored_docs]
