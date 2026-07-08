"""
멀티유저/멀티세션 RAG 챗봇 (Supabase users 테이블 기반)

실행 방법:
  cd 9.MultiService/code
  pip install -r requirements.txt
  streamlit run multiusers.py
  (또는) python -m streamlit run multiusers.py

DB 준비:
  Supabase SQL Editor에서 multiusers-ref.sql 전체 실행
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI, RateLimitError
from supabase import Client, create_client

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
LOGO_PATH = PROJECT_ROOT / "logo.png"

load_dotenv(dotenv_path=ENV_PATH)

EMBEDDING_MODEL = "text-embedding-ada-002"
CHAT_MODEL = "gpt-4o-mini"
EMBED_BATCH_SIZE = 10
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
PBKDF2_ITERATIONS = 100_000
MIN_SIMILARITY = 0.75

ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 AI 어시스턴트입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요. 주요 주제는 #, 세부는 ##, 구체 설명은 ###.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""

APP_CSS = """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
</style>
"""


def _resolve_log_dir() -> Path | None:
    import tempfile

    candidates = [
        PROJECT_ROOT / "logs",
        Path(tempfile.gettempdir()) / "multiusers_logs",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return candidate
        except (PermissionError, OSError):
            continue
    return None


def _setup_logging() -> logging.Logger:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    log_dir = _resolve_log_dir()
    if log_dir is not None:
        try:
            fh = logging.FileHandler(
                log_dir / f"multiusers_{datetime.now().strftime('%Y%m%d')}.log",
                encoding="utf-8",
            )
            fh.setLevel(logging.WARNING)
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except (PermissionError, OSError):
            pass

    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    for name in ("httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"):
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("multiusers")


logger = _setup_logging()


# ---------------------------------------------------------------------------
# Config & auth helpers
# ---------------------------------------------------------------------------
def describe_openai_error(exc: Exception) -> str:
    """OpenAI 예외를 사용자에게 보여줄 한국어 메시지로 변환합니다."""
    is_quota = isinstance(exc, RateLimitError) or "insufficient_quota" in str(exc)
    if is_quota:
        return (
            "OpenAI API 사용 한도(쿼터)가 초과되었습니다.\n\n"
            "https://platform.openai.com/settings/organization/billing 에서 "
            "결제 수단/크레딧 잔액을 확인한 뒤 다시 시도해 주세요.\n\n"
            f"원본 오류: `{exc}`"
        )
    return str(exc)


def get_config_value(key: str) -> str:
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return (os.getenv(key) or "").strip()


def load_required_keys() -> dict[str, str | None]:
    return {
        "OPENAI_API_KEY": get_config_value("OPENAI_API_KEY") or None,
        "SUPABASE_URL": get_config_value("SUPABASE_URL") or None,
        "SUPABASE_ANON_KEY": get_config_value("SUPABASE_ANON_KEY") or None,
    }


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"{salt}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, expected = stored_hash.split("$", 1)
    except ValueError:
        return False
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return secrets.compare_digest(digest.hex(), expected)


def get_supabase_client(url: str, key: str) -> Client:
    return create_client(url, key)


def remove_separators(text: str) -> str:
    out = re.sub(r"~~([^~]*)~~", r"\1", text)
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def get_current_user() -> dict[str, Any] | None:
    return st.session_state.get("logged_in_user")


def require_user_id() -> str:
    user = get_current_user()
    if not user:
        raise RuntimeError("로그인이 필요합니다.")
    return str(user["id"])


# ---------------------------------------------------------------------------
# User auth (DB users table)
# ---------------------------------------------------------------------------
def register_user(supabase: Client, login_id: str, password: str) -> dict[str, Any]:
    login_id = login_id.strip()
    if not login_id or not password:
        raise ValueError("아이디와 비밀번호를 모두 입력해 주세요.")

    existing = (
        supabase.table("users").select("id").eq("login_id", login_id).limit(1).execute()
    ).data or []
    if existing:
        raise ValueError("이미 사용 중인 아이디입니다.")

    user_id = str(uuid.uuid4())
    supabase.table("users").insert(
        {
            "id": user_id,
            "login_id": login_id,
            "password_hash": hash_password(password),
        }
    ).execute()
    return {"id": user_id, "login_id": login_id}


def login_user(supabase: Client, login_id: str, password: str) -> dict[str, Any]:
    login_id = login_id.strip()
    rows = (
        supabase.table("users")
        .select("id, login_id, password_hash")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    ).data or []
    if not rows:
        raise ValueError("아이디 또는 비밀번호가 올바르지 않습니다.")

    row = rows[0]
    if not verify_password(password, row["password_hash"]):
        raise ValueError("아이디 또는 비밀번호가 올바르지 않습니다.")

    return {"id": row["id"], "login_id": row["login_id"]}


# ---------------------------------------------------------------------------
# RAG helpers
# ---------------------------------------------------------------------------
def _format_memory_block(messages: list[dict[str, str]], max_items: int = 50) -> str:
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for msg in tail:
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        prefix = "사용자" if role == "user" else "어시스턴트"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def _build_rag_messages(question: str, context: str, memory_text: str) -> list[SystemMessage | HumanMessage]:
    sys = f"""{ANSWER_STYLE_SYSTEM}

아래 [대화 맥락]과 [참고 문서]를 활용해 답하세요. 참고 문서에 없는 내용은 추측하지 말고 한계를 밝히세요.
[대화 맥락]
{memory_text or "(없음)"}

[참고 문서]
{context}
"""
    return [SystemMessage(content=sys), HumanMessage(content=question)]


def _generate_followup_section(llm: ChatOpenAI, user_q: str, answer: str) -> str:
    prompt = (
        "다음 사용자 질문과 답변을 바탕으로, 이어서 물어볼 만한 후속 질문을 한국어로 정확히 3개만 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        "설명 문장이나 다른 텍스트는 출력하지 마세요.\n\n"
        f"[사용자 질문]\n{user_q}\n\n[답변]\n{answer[:8000]}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = remove_separators(str(getattr(out, "content", out) or ""))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Follow-up generation failed: %s", exc)
        return ""
    if not raw.strip():
        return ""
    return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"


def generate_session_title(client: OpenAI, first_question: str, first_answer: str) -> str:
    prompt = (
        "다음 첫 질문과 답변을 요약해 세션 제목을 한국어 12자 이내로 한 줄만 작성하세요.\n"
        "따옴표, 설명, 부가 문구 없이 제목만 출력하세요.\n\n"
        f"[질문]\n{first_question[:500]}\n\n[답변]\n{first_answer[:800]}"
    )
    try:
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        title = (response.choices[0].message.content or "").strip().strip("\"'")
        return title[:40] if title else "새 세션"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Session title generation failed: %s", exc)
        return first_question[:30] or "새 세션"


# ---------------------------------------------------------------------------
# Supabase data layer (user_id scoped)
# ---------------------------------------------------------------------------
def fetch_session_list(supabase: Client, user_id: str) -> list[dict[str, Any]]:
    response = (
        supabase.table("chat_sessions")
        .select("id, title, processed_files, updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return response.data or []


def fetch_session_messages(supabase: Client, user_id: str, session_id: str) -> list[dict[str, str]]:
    response = (
        supabase.table("chat_messages")
        .select("role, content")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .order("created_at")
        .execute()
    )
    return [{"role": row["role"], "content": row["content"]} for row in (response.data or [])]


def fetch_vector_file_names(supabase: Client, user_id: str, session_id: str) -> list[str]:
    response = (
        supabase.table("vector_documents")
        .select("file_name")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    return sorted({row["file_name"] for row in (response.data or []) if row.get("file_name")})


def delete_session_records(supabase: Client, user_id: str, session_id: str) -> None:
    (
        supabase.table("chat_sessions")
        .delete()
        .eq("user_id", user_id)
        .eq("id", session_id)
        .execute()
    )


def _replace_session_messages(
    supabase: Client,
    user_id: str,
    session_id: str,
    messages: list[dict[str, str]],
) -> None:
    (
        supabase.table("chat_messages")
        .delete()
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    if not messages:
        return
    rows = [
        {
            "user_id": user_id,
            "session_id": session_id,
            "role": msg["role"],
            "content": msg["content"],
        }
        for msg in messages
    ]
    supabase.table("chat_messages").insert(rows).execute()


def upsert_current_session(
    supabase: Client,
    openai_client: OpenAI,
    user_id: str,
    session_id: str | None,
    messages: list[dict[str, str]],
    processed_files: list[str],
    title: str | None = None,
) -> str:
    now_iso = datetime.now().isoformat()
    if not title and len(messages) >= 2:
        first_q = next((m["content"] for m in messages if m["role"] == "user"), "")
        first_a = next((m["content"] for m in messages if m["role"] == "assistant"), "")
        title = generate_session_title(openai_client, first_q, first_a)
    title = title or "새 세션"

    payload = {
        "title": title,
        "processed_files": processed_files,
        "updated_at": now_iso,
    }

    if session_id:
        (
            supabase.table("chat_sessions")
            .update(payload)
            .eq("user_id", user_id)
            .eq("id", session_id)
            .execute()
        )
        _replace_session_messages(supabase, user_id, session_id, messages)
        return session_id

    new_id = str(uuid.uuid4())
    supabase.table("chat_sessions").insert(
        {
            "id": new_id,
            "user_id": user_id,
            "title": title,
            "processed_files": processed_files,
            "updated_at": now_iso,
        }
    ).execute()
    _replace_session_messages(supabase, user_id, new_id, messages)
    return new_id


def insert_new_session_snapshot(
    supabase: Client,
    openai_client: OpenAI,
    user_id: str,
    source_session_id: str | None,
    messages: list[dict[str, str]],
    processed_files: list[str],
) -> str:
    first_q = next((m["content"] for m in messages if m["role"] == "user"), "새 세션")
    first_a = next((m["content"] for m in messages if m["role"] == "assistant"), "")
    title = generate_session_title(openai_client, first_q, first_a) if first_a else first_q[:30]

    new_id = str(uuid.uuid4())
    supabase.table("chat_sessions").insert(
        {
            "id": new_id,
            "user_id": user_id,
            "title": title,
            "processed_files": processed_files,
            "updated_at": datetime.now().isoformat(),
        }
    ).execute()
    _replace_session_messages(supabase, user_id, new_id, messages)

    if source_session_id:
        copy_vector_documents(supabase, user_id, source_session_id, new_id)

    return new_id


def copy_vector_documents(
    supabase: Client,
    user_id: str,
    source_session_id: str,
    target_session_id: str,
) -> None:
    response = (
        supabase.table("vector_documents")
        .select("file_name, content, metadata, embedding")
        .eq("user_id", user_id)
        .eq("session_id", source_session_id)
        .execute()
    )
    rows = response.data or []
    batch: list[dict[str, Any]] = []
    for row in rows:
        batch.append(
            {
                "user_id": user_id,
                "session_id": target_session_id,
                "file_name": row["file_name"],
                "content": row["content"],
                "metadata": row.get("metadata") or {},
                "embedding": row["embedding"],
            }
        )
        if len(batch) >= EMBED_BATCH_SIZE:
            supabase.table("vector_documents").insert(batch).execute()
            batch = []
    if batch:
        supabase.table("vector_documents").insert(batch).execute()


def store_pdf_vectors(
    supabase: Client,
    user_id: str,
    session_id: str,
    uploaded_files: list[Any],
    openai_key: str,
) -> list[str]:
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=openai_key)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    processed_names: list[str] = []

    for uploaded in uploaded_files:
        file_name = uploaded.name
        suffix = Path(file_name).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name

        try:
            docs = PyPDFLoader(tmp_path).load()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if not docs:
            continue

        for doc in docs:
            doc.metadata["file_name"] = file_name

        splits = splitter.split_documents(docs)
        if not splits:
            continue

        (
            supabase.table("vector_documents")
            .delete()
            .eq("user_id", user_id)
            .eq("session_id", session_id)
            .eq("file_name", file_name)
            .execute()
        )

        for start in range(0, len(splits), EMBED_BATCH_SIZE):
            batch_docs = splits[start : start + EMBED_BATCH_SIZE]
            texts = [doc.page_content for doc in batch_docs]
            vectors = embeddings.embed_documents(texts)
            rows = [
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "file_name": file_name,
                    "content": text,
                    "metadata": doc.metadata or {},
                    "embedding": vector,
                }
                for doc, text, vector in zip(batch_docs, texts, vectors, strict=True)
            ]
            supabase.table("vector_documents").insert(rows).execute()

        processed_names.append(file_name)

    return processed_names


def search_session_documents(
    supabase: Client,
    user_id: str,
    session_id: str,
    query: str,
    openai_key: str,
    match_count: int = 10,
) -> list[Document]:
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=openai_key)
    query_embedding = embeddings.embed_query(query)

    try:
        response = supabase.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_embedding,
                "match_count": match_count,
                "filter_session_id": session_id,
                "filter_user_id": user_id,
            },
        ).execute()
        rows = response.data or []
        # 질문과 무관한 청크가 섞여 엉뚱한 내용(예: 문서 속 다른 사람 이름 등)이
        # 답변에 끼어드는 것을 막기 위해 유사도가 낮은 청크는 제외합니다.
        relevant_rows = [r for r in rows if (r.get("similarity") or 0) >= MIN_SIMILARITY]
        return [
            Document(
                page_content=row["content"],
                metadata={
                    "file_name": row.get("file_name"),
                    "session_id": row.get("session_id"),
                    "similarity": row.get("similarity"),
                },
            )
            for row in relevant_rows
        ]
    except Exception as exc:  # noqa: BLE001
        logger.warning("RPC vector search failed, fallback filter: %s", exc)
        response = (
            supabase.table("vector_documents")
            .select("file_name, content, metadata")
            .eq("user_id", user_id)
            .eq("session_id", session_id)
            .limit(match_count)
            .execute()
        )
        return [
            Document(page_content=row["content"], metadata=row.get("metadata") or {})
            for row in (response.data or [])
        ]


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def _init_session() -> None:
    defaults = {
        "logged_in_user": None,
        "chat_history": [],
        "conversation_memory": [],
        "current_session_id": None,
        "processed_names": [],
        "session_list": [],
        "selected_session_id": None,
        "vector_files_display": [],
        "auto_loaded": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_screen_state() -> None:
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.current_session_id = None
    st.session_state.processed_names = []
    st.session_state.vector_files_display = []
    st.session_state.selected_session_id = None
    st.session_state.auto_loaded = False


def logout_user() -> None:
    st.session_state.logged_in_user = None
    clear_screen_state()
    st.session_state.session_list = []


def load_session_into_state(supabase: Client, user_id: str, session_id: str) -> None:
    session_rows = (
        supabase.table("chat_sessions")
        .select("id, title, processed_files")
        .eq("user_id", user_id)
        .eq("id", session_id)
        .limit(1)
        .execute()
    ).data or []
    if not session_rows:
        st.warning("선택한 세션을 찾을 수 없습니다.")
        return

    messages = fetch_session_messages(supabase, user_id, session_id)
    files = session_rows[0].get("processed_files") or []
    if isinstance(files, str):
        try:
            files = json.loads(files)
        except json.JSONDecodeError:
            files = []

    st.session_state.current_session_id = session_id
    st.session_state.selected_session_id = session_id
    st.session_state.chat_history = messages
    st.session_state.conversation_memory = messages[-50:]
    st.session_state.processed_names = list(files)
    st.session_state.vector_files_display = fetch_vector_file_names(supabase, user_id, session_id)


def auto_save_session(supabase: Client, openai_client: OpenAI, user_id: str) -> None:
    messages = st.session_state.chat_history
    if not messages and not st.session_state.processed_names:
        return

    st.session_state.current_session_id = upsert_current_session(
        supabase,
        openai_client,
        user_id,
        st.session_state.current_session_id,
        messages,
        st.session_state.processed_names,
    )
    st.session_state.session_list = fetch_session_list(supabase, user_id)
    st.session_state.selected_session_id = st.session_state.current_session_id


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def inject_app_css() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)


def render_dashboard_header() -> None:
    col1, col2, col3 = st.columns([1, 4, 1])
    with col1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with col2:
        st.markdown(
            """
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">숭실대학교</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
""",
            unsafe_allow_html=True,
        )
    with col3:
        st.empty()


def render_auth_page(supabase: Client) -> None:
    inject_app_css()

    st.markdown("<br><br>", unsafe_allow_html=True)
    _, center, _ = st.columns([1, 2, 1])

    with center:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=160)
        st.markdown(
            """
<h1 style="text-align:center;">
  <span style="color:#1f77b4;">숭실대학교</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
""",
            unsafe_allow_html=True,
        )

        tab_login, tab_signup = st.tabs(["로그인", "회원가입"])

        with tab_login:
            login_id = st.text_input("아이디", key="login_id_input")
            login_pw = st.text_input("비밀번호", type="password", key="login_pw_input")
            if st.button("로그인", use_container_width=True):
                try:
                    user = login_user(supabase, login_id, login_pw)
                    st.session_state.logged_in_user = user
                    st.session_state.session_list = fetch_session_list(supabase, user["id"])
                    st.success(f"{user['login_id']}님, 환영합니다.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))

        with tab_signup:
            signup_id = st.text_input("아이디", key="signup_id_input")
            signup_pw = st.text_input("비밀번호", type="password", key="signup_pw_input")
            signup_pw2 = st.text_input("비밀번호 확인", type="password", key="signup_pw2_input")
            if st.button("회원가입", use_container_width=True):
                if signup_pw != signup_pw2:
                    st.error("비밀번호 확인이 일치하지 않습니다.")
                else:
                    try:
                        user = register_user(supabase, signup_id, signup_pw)
                        st.session_state.logged_in_user = user
                        st.session_state.session_list = fetch_session_list(supabase, user["id"])
                        st.success("회원가입이 완료되었습니다. 자동 로그인되었습니다.")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))


def render_sidebar(supabase: Client, openai_client: OpenAI, user_id: str, login_id: str) -> None:
    with st.sidebar:
        st.markdown(f"### 👤 {login_id}")
        if st.button("로그아웃", use_container_width=True):
            logout_user()
            st.rerun()

        st.markdown("---")
        st.markdown("### 세션 관리")

        sessions = st.session_state.session_list
        options = {row["id"]: row["title"] for row in sessions}
        option_ids = list(options.keys())

        if option_ids:
            current = st.session_state.selected_session_id
            index = option_ids.index(current) if current in option_ids else 0
            selected_id = st.selectbox(
                "세션 선택",
                option_ids,
                index=index,
                format_func=lambda sid: options.get(sid, sid),
                key="session_selectbox",
            )
            if selected_id != st.session_state.selected_session_id:
                load_session_into_state(supabase, user_id, selected_id)
                st.rerun()
        else:
            st.caption("저장된 세션이 없습니다.")

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("세션저장", use_container_width=True):
                if not st.session_state.chat_history and not st.session_state.processed_names:
                    st.warning("저장할 대화 또는 문서가 없습니다.")
                else:
                    new_id = insert_new_session_snapshot(
                        supabase,
                        openai_client,
                        user_id,
                        st.session_state.current_session_id,
                        st.session_state.chat_history,
                        st.session_state.processed_names,
                    )
                    st.session_state.current_session_id = new_id
                    st.session_state.selected_session_id = new_id
                    st.session_state.session_list = fetch_session_list(supabase, user_id)
                    st.success("새 세션이 저장되었습니다.")
                    st.rerun()

            if st.button("세션삭제", use_container_width=True):
                target = st.session_state.selected_session_id or st.session_state.current_session_id
                if not target:
                    st.warning("삭제할 세션을 선택해 주세요.")
                else:
                    delete_session_records(supabase, user_id, target)
                    st.session_state.session_list = fetch_session_list(supabase, user_id)
                    if st.session_state.current_session_id == target:
                        clear_screen_state()
                    st.session_state.selected_session_id = None
                    st.success("세션이 삭제되었습니다.")
                    st.rerun()

        with btn_col2:
            if st.button("세션로드", use_container_width=True):
                target = st.session_state.selected_session_id
                if not target:
                    st.warning("로드할 세션을 선택해 주세요.")
                else:
                    load_session_into_state(supabase, user_id, target)
                    st.success("세션을 불러왔습니다.")
                    st.rerun()

            if st.button("화면초기화", use_container_width=True):
                clear_screen_state()
                st.rerun()

        if st.button("vectordb", use_container_width=True):
            session_id = st.session_state.current_session_id
            if not session_id:
                st.warning("현재 활성 세션이 없습니다. PDF를 처리하거나 세션을 로드해 주세요.")
            else:
                files = fetch_vector_file_names(supabase, user_id, session_id)
                st.session_state.vector_files_display = files
                if files:
                    st.info("Vector DB 파일 목록:\n" + "\n".join(f"- {name}" for name in files))
                else:
                    st.info("현재 세션 Vector DB에 저장된 파일이 없습니다.")

        st.markdown("---")
        uploads = st.file_uploader("PDF 파일 업로드", type=["pdf"], accept_multiple_files=True)
        if st.button("파일 처리하기"):
            if not uploads:
                st.warning("업로드된 PDF가 없습니다.")
            else:
                if not st.session_state.current_session_id:
                    st.session_state.current_session_id = str(uuid.uuid4())
                    supabase.table("chat_sessions").insert(
                        {
                            "id": st.session_state.current_session_id,
                            "user_id": user_id,
                            "title": "새 세션",
                            "processed_files": [],
                        }
                    ).execute()

                try:
                    names = store_pdf_vectors(
                        supabase,
                        user_id,
                        st.session_state.current_session_id,
                        list(uploads),
                        get_config_value("OPENAI_API_KEY"),
                    )
                    merged = sorted(set(st.session_state.processed_names + names))
                    st.session_state.processed_names = merged
                    (
                        supabase.table("chat_sessions")
                        .update({"processed_files": merged, "updated_at": datetime.now().isoformat()})
                        .eq("user_id", user_id)
                        .eq("id", st.session_state.current_session_id)
                        .execute()
                    )
                    st.session_state.vector_files_display = fetch_vector_file_names(
                        supabase, user_id, st.session_state.current_session_id
                    )
                    auto_save_session(supabase, openai_client, user_id)
                    st.success("PDF 처리 및 세션 자동 저장이 완료되었습니다.")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("PDF processing failed: %s", exc)
                    st.error(f"PDF 처리 중 오류가 발생했습니다.\n\n{describe_openai_error(exc)}")

        if st.session_state.processed_names:
            st.markdown("**처리된 파일**")
            for name in st.session_state.processed_names:
                st.text(f"- {name}")

        if st.session_state.vector_files_display:
            st.markdown("**Vector DB 파일**")
            for name in st.session_state.vector_files_display:
                st.text(f"- {name}")

        st.markdown("---")
        st.text(
            f"모델: {CHAT_MODEL}\n"
            f"Embedding: {EMBEDDING_MODEL}\n"
            f"현재 세션 ID: {st.session_state.current_session_id or '없음'}\n"
            f"메시지 수: {len(st.session_state.chat_history)}"
        )


def render_dashboard(supabase: Client, openai_client: OpenAI, keys: dict[str, str]) -> None:
    user = get_current_user()
    if not user:
        return

    user_id = str(user["id"])
    login_id = str(user["login_id"])

    inject_app_css()
    render_dashboard_header()

    if not st.session_state.session_list:
        st.session_state.session_list = fetch_session_list(supabase, user_id)

    if (
        not st.session_state.auto_loaded
        and st.session_state.session_list
        and not st.session_state.chat_history
    ):
        latest_id = st.session_state.session_list[0]["id"]
        load_session_into_state(supabase, user_id, latest_id)
        st.session_state.auto_loaded = True

    render_sidebar(supabase, openai_client, user_id, login_id)

    st.markdown(
        f"### 환영합니다, **{login_id}**님\n"
        "PDF를 업로드하고 질문하면 문서 기반으로 답변해 드립니다."
    )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(remove_separators(msg["content"]))

    user_input = st.chat_input("질문을 입력하세요")
    if not user_input:
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.conversation_memory.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""

        try:
            session_id = st.session_state.current_session_id
            if not session_id:
                session_id = str(uuid.uuid4())
                supabase.table("chat_sessions").insert(
                    {
                        "id": session_id,
                        "user_id": user_id,
                        "title": "새 세션",
                        "processed_files": [],
                    }
                ).execute()
                st.session_state.current_session_id = session_id

            vector_files = fetch_vector_file_names(supabase, user_id, session_id)
            if not vector_files:
                full_answer = (
                    "# 안내\n\n"
                    "RAG 답변을 위해 사이드바에서 PDF를 업로드한 뒤 **파일 처리하기**를 눌러 주세요."
                )
                placeholder.markdown(remove_separators(full_answer))
            else:
                llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.7, api_key=keys["OPENAI_API_KEY"])
                mem_txt = _format_memory_block(st.session_state.conversation_memory[:-1])
                docs = search_session_documents(
                    supabase,
                    user_id,
                    session_id,
                    user_input,
                    keys["OPENAI_API_KEY"],
                )
                context = "\n\n".join(doc.page_content for doc in docs)
                messages = _build_rag_messages(user_input, context, mem_txt)

                acc = ""
                for chunk in llm.stream(messages):
                    piece = getattr(chunk, "content", "") or ""
                    if piece:
                        acc += piece
                        placeholder.markdown(remove_separators(acc) + "▌")
                full_answer = remove_separators(acc)
                placeholder.markdown(full_answer)

                follow = _generate_followup_section(
                    ChatOpenAI(model=CHAT_MODEL, temperature=0.3, api_key=keys["OPENAI_API_KEY"]),
                    user_input,
                    full_answer,
                )
                if follow:
                    full_answer += follow
                    placeholder.markdown(remove_separators(full_answer))

        except Exception as exc:  # noqa: BLE001
            logger.warning("Answer generation failed: %s", exc)
            full_answer = f"# 오류\n\n요청을 처리하는 중 문제가 발생했습니다.\n\n{describe_openai_error(exc)}"
            placeholder.markdown(remove_separators(full_answer))

    st.session_state.chat_history.append({"role": "assistant", "content": full_answer})
    st.session_state.conversation_memory.append({"role": "assistant", "content": full_answer})
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

    auto_save_session(supabase, openai_client, user_id)


def main() -> None:
    st.set_page_config(page_title="숭실대학교 RAG 챗봇", page_icon="📚", layout="wide")
    _init_session()

    keys = load_required_keys()
    missing = [name for name, value in keys.items() if not value]
    if missing:
        st.error(
            "필수 API Key가 로드되지 않았습니다. fintech/.env 또는 Streamlit secrets를 확인해 주세요."
        )
        st.caption(f"누락 변수: {', '.join(missing)} | 확인 경로: {ENV_PATH.resolve()}")
        return

    supabase = get_supabase_client(keys["SUPABASE_URL"], keys["SUPABASE_ANON_KEY"])
    openai_client = OpenAI(api_key=keys["OPENAI_API_KEY"])

    if not get_current_user():
        render_auth_page(supabase)
        return

    render_dashboard(supabase, openai_client, keys)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
