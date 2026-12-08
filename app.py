import json
import logging
import threading
import time
import traceback
import urllib.request
from dataclasses import dataclass

import streamlit as st
import weaviate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from cassandra.cluster import Cluster
from cassandra.policies import DCAwareRoundRobinPolicy
from langchain_weaviate.vectorstores import WeaviateVectorStore
from weaviate.exceptions import WeaviateConnectionError

import backends
import conversation
import rag
from access import Access, check_access
from notify import alert_new_user
from chats import CassandraChatStore, Chat
from summarizer import Activity, Summarizer
from users import APPROVED, BLOCKED, PENDING, CassandraUserStore
from config import (
    ADMIN_EMAIL,
    CASSANDRA_HOSTS,
    CASSANDRA_KEYSPACE,
    CASSANDRA_PORT,
    CHAT_HISTORY_KEEP,
    CHAT_PINNED_MAX,
    EMBEDDER_MODEL,
    HISTORY_BUDGET_TOKENS,
    HISTORY_TRIM_TO_TOKENS,
    LLM_MODEL,
    LLM_MODEL_BIG,
    LLM_REASONING,
    OLLAMA_BIG_COOLDOWN,
    OLLAMA_BIG_NAME,
    OLLAMA_BIG_PROBE_TTL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_CTX_BIG,
    OLLAMA_SMALL_NAME,
    OLLAMA_TEMPERATURE,
    OLLAMA_URL,
    OLLAMA_URL_CHAT,
    OLLAMA_URL_BIG,
    RETRIEVAL_K,
    REOPEN_KEEP_EXCHANGES,
    RETRIEVAL_MAX_DISTANCE,
    SUMMARY_IDLE_MINUTES,
    SUMMARY_SCAN_SECONDS,
    WEAVIATE_CLASS_NAME,
    WEAVIATE_GRPC_PORT,
    WEAVIATE_GRPC_SECURE,
    WEAVIATE_HTTP_PORT,
    WEAVIATE_HTTP_SECURE,
    WEAVIATE_URL,
)
from html_templates import DISMISS_KEYBOARD_ON_SEND, THINKING_INDICATOR, TYPING_INDICATOR, css
from extract import FILE_TYPES, ExtractError, extract
from timing import format_duration

LOGO = "static/logo.png"
BOT_AVATAR = "static/bot.png"
USER_AVATAR = "static/user.png"

log = logging.getLogger("informatica")
# Streamlit leaves the root logger at WARNING; the per-answer token and timing
# lines are INFO. Every rerun re-executes this module, hence the guard.
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def turn(role: str, index: int):
    """A chat message wrapped in a keyed container.

    Streamlit renders *custom image* avatars as stChatMessageAvatarCustom for both
    roles, so the avatar testid can't distinguish them in CSS. st.container(key=...)
    emits an "st-key-<key>" class on the wrapper, which the stylesheet keys off to
    tint the user's turn only.
    """
    return st.container(key=f"{role}turn-{index}")


# --------------------------------------------------------------------------
# Resources
#
# st.cache_resource keeps one client per server process. The previous version
# stashed the Weaviate client in session_state and closed it at the end of every
# run, so each rerun reconnected a client it had just torn down.
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_weaviate_client():
    host = WEAVIATE_URL.replace("http://", "").replace("https://", "").strip("/")
    client = weaviate.connect_to_custom(
        http_host=host,
        http_port=WEAVIATE_HTTP_PORT,
        http_secure=WEAVIATE_HTTP_SECURE,
        grpc_host=host,
        grpc_port=WEAVIATE_GRPC_PORT,
        grpc_secure=WEAVIATE_GRPC_SECURE,
    )
    if not client.collections.exists(WEAVIATE_CLASS_NAME):
        # "text" is the property WeaviateVectorStore writes chunks into.
        client.collections.create(WEAVIATE_CLASS_NAME, properties=rag.collection_properties())
    else:
        # Collections from before documents were per-user: add the owner field
        # and hand the existing documents to the admin.
        rag.ensure_owner_property(client, WEAVIATE_CLASS_NAME)
        moved = rag.assign_unowned(client, WEAVIATE_CLASS_NAME, ADMIN_EMAIL)
        if moved:
            log.warning("assigned %d unowned chunks to %s", moved, ADMIN_EMAIL)
    return client


@st.cache_resource(show_spinner=False)
def get_user_store() -> CassandraUserStore:
    """Raises if Cassandra is unreachable; cache_resource does not cache failures,
    so the next rerun simply tries again."""
    cluster = Cluster(
        CASSANDRA_HOSTS,
        port=CASSANDRA_PORT,
        connect_timeout=3,
        load_balancing_policy=DCAwareRoundRobinPolicy(local_dc="dc1"),
        protocol_version=5,
    )
    store = CassandraUserStore(cluster.connect(), CASSANDRA_KEYSPACE)
    store.ensure_schema()
    return store


@st.cache_resource(show_spinner=False)
def get_chat_store() -> CassandraChatStore:
    """Shares the user store's session (and its keyspace)."""
    store = CassandraChatStore(
        get_user_store().session, CASSANDRA_KEYSPACE,
        keep=CHAT_HISTORY_KEEP, pinned_max=CHAT_PINNED_MAX,
    )
    store.ensure_schema()
    return store


def current_chat() -> Chat:
    """The chat on screen. A new one lives only in the session until its first
    answer is saved."""
    chat = st.session_state.get("chat")
    if chat is None or chat.owner != current_owner():
        chat = st.session_state.chat = Chat(owner=current_owner())
    return chat


def save_chat(chat: Chat) -> None:
    """Best effort: a Cassandra hiccup must not cost the user their answer."""
    try:
        get_chat_store().save(chat)
    except Exception:
        log.warning("could not save chat %s", chat.chat_id, exc_info=True)
        st.toast("This chat could not be saved.", icon="⚠️")


def current_owner() -> str:
    """Email of the signed-in user; every document operation is scoped to it."""
    return st.session_state["user_email"]


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return OllamaEmbeddings(base_url=OLLAMA_URL, model=EMBEDDER_MODEL)


@st.cache_resource(show_spinner=False)
def get_vectorstore():
    return WeaviateVectorStore(
        client=get_weaviate_client(),
        index_name=WEAVIATE_CLASS_NAME,
        text_key="text",
        embedding=get_embeddings(),
    )


# --------------------------------------------------------------------------
# Chat backend selection: big (optional, ephemeral) with fallback to small
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Backend:
    name: str
    url: str
    model: str
    num_ctx: int
    # True streams the model's reasoning separately (used only to show
    # "Thinking..."); None leaves it to the model and must be used for models
    # without thinking support, which reject reasoning=True.
    reasoning: bool | None = None


SMALL = Backend(OLLAMA_SMALL_NAME, OLLAMA_URL_CHAT, LLM_MODEL, OLLAMA_NUM_CTX, reasoning=LLM_REASONING)
BIG = Backend(OLLAMA_BIG_NAME, OLLAMA_URL_BIG, LLM_MODEL_BIG, OLLAMA_NUM_CTX_BIG, reasoning=True)
BIG_MODEL_EMAIL = "amibadesign@gmail.com"
MODEL_CHOICE_KEY = "chat_model"

# A cold load of the big model from disk takes over a minute; give up after this.
BIG_WARMUP_TIMEOUT = 300


@st.cache_resource(show_spinner=False)
def _big_state() -> dict:
    """Process-wide, shared across sessions."""
    return {"down_until": 0.0, "warming_until": 0.0}


def _get_json(path: str) -> dict:
    with urllib.request.urlopen(f"{OLLAMA_URL_BIG}{path}", timeout=1) as resp:
        return json.load(resp)


@st.cache_data(ttl=OLLAMA_BIG_PROBE_TTL, show_spinner=False)
def _probe_big() -> str:
    """"ready" (model in VRAM), "cold" (pulled but not loaded) or "down".

    Checking /api/tags avoids routing to a freshly started node that is still
    downloading the model; checking /api/ps avoids making a user wait for a cold
    load, which reads 17GB from disk.
    """
    try:
        if backends.model_loaded(_get_json("/api/ps"), LLM_MODEL_BIG, OLLAMA_NUM_CTX_BIG):
            return "ready"
        return "cold" if backends.model_pulled(_get_json("/api/tags"), LLM_MODEL_BIG) else "down"
    except Exception:
        return "down"


def _warm_big() -> None:
    """Load the big model in the background, once at a time across sessions.

    An empty /api/generate request loads the model without generating. It uses
    the same num_ctx as chat requests so the loaded copy is the one chat uses.
    """
    state = _big_state()
    if time.time() < state["warming_until"]:
        return
    state["warming_until"] = time.time() + BIG_WARMUP_TIMEOUT

    def run() -> None:
        body = json.dumps(backends.with_shift_disabled({
            "model": LLM_MODEL_BIG,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": {"num_ctx": OLLAMA_NUM_CTX_BIG},
        })).encode()
        req = urllib.request.Request(
            f"{OLLAMA_URL_BIG}/api/generate", data=body,
            headers={"Content-Type": "application/json"},
        )
        started = time.time()
        try:
            with urllib.request.urlopen(req, timeout=BIG_WARMUP_TIMEOUT) as resp:
                resp.read()
            log.info("warmed %s on %s in %.0fs", LLM_MODEL_BIG, OLLAMA_BIG_NAME, time.time() - started)
        except Exception:
            log.warning("warm-up of %s failed", LLM_MODEL_BIG, exc_info=True)
        finally:
            state["warming_until"] = 0.0
            _probe_big.clear()

    threading.Thread(target=run, daemon=True, name="warm-big").start()


def big_status() -> str:
    """"off", "down", "warming" or "ready". A cold model starts warming."""
    if not OLLAMA_URL_BIG:
        return "off"
    if time.time() < _big_state()["down_until"]:
        return "down"
    status = _probe_big()
    if status == "cold":
        _warm_big()
        return "warming"
    return status


def mark_big_down() -> None:
    _big_state()["down_until"] = time.time() + OLLAMA_BIG_COOLDOWN
    _probe_big.clear()


def can_use_big_model() -> bool:
    email = (st.user.get("email") or "").strip().lower()
    return (
        st.user.is_logged_in
        and st.user.get("email_verified") is True
        and email == BIG_MODEL_EMAIL
    )


def pick_backend(model_choice: str) -> Backend:
    if model_choice == "big" and can_use_big_model() and big_status() == "ready":
        return BIG
    return SMALL


@st.cache_resource(show_spinner=False)
def get_llm(url: str, model: str, num_ctx: int, temperature: float, reasoning: bool | None):
    return ChatOllama(
        model=model,
        base_url=url,
        temperature=temperature,
        num_ctx=num_ctx,
        keep_alive=OLLAMA_KEEP_ALIVE,
        reasoning=reasoning,
        # Same runner options as OpenClaw, so the shared model stays loaded.
        sync_client_kwargs={"transport": backends.NoShiftTransport()},
    )


@st.cache_resource(show_spinner=False)
def get_activity() -> Activity:
    return Activity()


@st.cache_resource(show_spinner=False)
def start_summarizer(_store: CassandraChatStore) -> Summarizer:
    """Once per process. Uses the small backend's own LLM object, so summaries
    run on the same Ollama runner as chat."""
    summarizer = Summarizer(
        _store,
        get_llm(SMALL.url, SMALL.model, SMALL.num_ctx, OLLAMA_TEMPERATURE, SMALL.reasoning),
        idle_minutes=SUMMARY_IDLE_MINUTES,
        keep_exchanges=REOPEN_KEEP_EXCHANGES,
        is_busy=lambda: get_activity().busy,
    )
    summarizer.start(SUMMARY_SCAN_SECONDS)
    return summarizer


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------

def gather_context(question: str, mode: str, files: list[str] | None = None) -> list[rag.Hit]:
    """Retrieved excerpts for this turn, honouring the sidebar retrieval mode.

    "Auto" keeps only chunks within RETRIEVAL_MAX_DISTANCE of the question, so a
    message that has nothing to do with the library contributes no context at all.

    A message that came with attached ``files`` draws only on those files, and
    always: the user attached them to be used, so neither the mode nor the
    distance threshold applies.
    """
    if files:
        try:
            return rag.retrieve(
                get_weaviate_client(), get_embeddings(), WEAVIATE_CLASS_NAME, question,
                RETRIEVAL_K, owner=current_owner(), files=files,
            )
        except Exception:
            log.warning("retrieval from attached files failed", exc_info=True)
            return []

    if mode == "Never":
        return []

    try:
        hits = rag.retrieve(
            get_weaviate_client(),
            get_embeddings(),
            WEAVIATE_CLASS_NAME,
            question,
            RETRIEVAL_K,
            owner=current_owner(),
        )
    except Exception:
        # A retrieval failure should degrade to plain chat, not break the reply.
        return []

    if mode == "Always":
        return hits
    return [h for h in hits if h.distance <= RETRIEVAL_MAX_DISTANCE]


def render_sources(hits: list[rag.Hit]) -> None:
    if not hits:
        return
    names = ", ".join(dict.fromkeys(h.file_name for h in hits))
    with st.expander(f"Sources · {names}"):
        for hit in hits:
            st.caption(f"**{hit.file_name}** — {hit.similarity:.0%} match")
            st.text(hit.text[:700] + ("…" if len(hit.text) > 700 else ""))


def backend_label(backend: Backend) -> str:
    return f"{backend.model} · {backend.name}"

def _stream_from(backend: Backend, messages, placeholder) -> tuple[str, dict]:
    """Stream one answer. Returns the raw text and the final chunk's metadata.

    The text is kept exactly as generated (not stripped): it goes back to the
    model in the next prompt, which llama.cpp can only serve from its cache if
    it matches what was generated.
    """
    llm = get_llm(backend.url, backend.model, backend.num_ctx, OLLAMA_TEMPERATURE, backend.reasoning)
    parts: list[str] = []
    metadata: dict = {}
    thinking = False
    for chunk in llm.stream(messages):
        if chunk.response_metadata.get("done"):
            metadata = chunk.response_metadata
        text = chunk.content
        if not text:
            # Reasoning is never shown, only signalled, so a long think doesn't
            # look like a hang.
            if not parts and not thinking and chunk.additional_kwargs.get("reasoning_content"):
                placeholder.markdown(THINKING_INDICATOR, unsafe_allow_html=True)
                thinking = True
            continue
        parts.append(text)
        placeholder.markdown("".join(parts) + " ▌")
    return "".join(parts), metadata

def stream_reply(messages, model_choice: str) -> tuple[str, Backend, dict]:
    """Stream the model's answer into the page.

    Tries the selected backend when available. If the big backend fails (the desktop
    was switched off or the GPU got claimed by a game mid-answer) the reply is
    restarted from scratch on the small backend, and the big one is skipped for
    OLLAMA_BIG_COOLDOWN seconds so later turns don't pay for the failure again.
    """
    placeholder = st.empty()
    placeholder.markdown(TYPING_INDICATOR, unsafe_allow_html=True)

    backend = pick_backend(model_choice)
    try:
        answer, metadata = _stream_from(backend, messages, placeholder)
    except Exception:
        if backend is SMALL:
            raise
        mark_big_down()
        backend = SMALL
        placeholder.markdown(TYPING_INDICATOR, unsafe_allow_html=True)
        answer, metadata = _stream_from(backend, messages, placeholder)

    placeholder.markdown(answer.strip() or "_(empty response)_")
    return answer, backend, metadata


def refresh_summary(chat: Chat) -> None:
    """Pick up a summary the idle thread stored since this chat was opened."""
    try:
        stored = get_chat_store().load(chat.owner, chat.chat_id)
    except Exception:
        log.warning("could not read the summary of chat %s", chat.chat_id, exc_info=True)
        return
    if stored and stored.summary_upto > chat.summary_upto:
        chat.summary, chat.summary_upto = stored.summary, stored.summary_upto


def index_files(uploads) -> list[tuple[str, int]]:
    """Parse and embed uploaded files into the signed-in user's library.

    Returns (name, chunks) for each file stored. A file that can't be read gets
    an error notification and is skipped; the others still go in. Uploading a
    file with the name of one already in the user's library replaces it.
    """
    stored = []
    for upload in uploads or []:
        name = upload.name
        try:
            text = extract(name, upload.getvalue())
            with st.spinner(f"Indexing {name}…"):
                started = time.monotonic()
                chunks = rag.store_document(
                    get_vectorstore(), name, text, owner=current_owner(),
                    client=get_weaviate_client(), class_name=WEAVIATE_CLASS_NAME,
                )
            log.info("indexed %s: %d chars, %d chunks in %.1fs",
                     name, len(text), chunks, time.monotonic() - started)
            stored.append((name, chunks))
        except ExtractError as exc:
            st.toast(f"**{name}** could not be read: {exc}.", icon="⚠️")
        except Exception as exc:
            log.warning("indexing %s failed", name, exc_info=True)
            st.toast(f"**{name}** could not be added to your library ({type(exc).__name__}).", icon="⚠️")
    return stored


def render_attachments(files: list[str]) -> None:
    if files:
        st.caption(" · ".join(f"📎 {name}" for name in files))


def answer(question: str, mode: str, uploads=(), *, model_choice: str = "small") -> None:
    started = time.monotonic()  # the caption shows the whole wait, retrieval included
    chat = current_chat()
    messages = chat.messages
    index = len(messages)

    with turn("user", index), st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)
        files = [name for name, _ in index_files(uploads)]
        render_attachments(files)

    with turn("assistant", index + 1), st.chat_message("assistant", avatar=BOT_AVATAR), get_activity():
        try:
            hits = gather_context(question, mode, files)
            asked = conversation.user_message(question, [(h.file_name, h.text, h.distance) for h in hits],
                                              files)
            # The question joins the chat only together with its answer, so a
            # failed or interrupted answer leaves the chat as it was.
            if conversation.prompt_tokens(chat, asked) > HISTORY_BUDGET_TOKENS:
                refresh_summary(chat)
            if conversation.fit_window(chat, asked, HISTORY_BUDGET_TOKENS, HISTORY_TRIM_TO_TOKENS,
                                       summary=chat.summary):
                log.info("chat %s: window moved to message %d of %d",
                         chat.chat_id, chat.window_start, len(messages))
            payload = conversation.window_payload(chat, asked)

            reply, backend, metadata = stream_reply(payload, model_choice)
            elapsed = time.monotonic() - started
            caption = f"{backend_label(backend)} · {format_duration(elapsed)}"
            st.caption(caption)
            render_sources(hits)
        except Exception as exc:
            st.error(f"Something went wrong: {exc}", icon="⚠️")
            st.caption(traceback.format_exc())
            return

    usage = conversation.usage_from(metadata, chat, payload)
    log.info(
        "answer on %s: prompt %d tokens (%d chars) read in %.1fs, %d tokens written in %.1fs, "
        "load %.1fs, wall %.1fs",
        backend.name, usage["prompt_tokens"], conversation.payload_chars(payload),
        usage["prompt_seconds"], usage["output_tokens"], usage["output_seconds"],
        usage["load_seconds"], elapsed,
    )
    messages.append(asked)
    messages.append({"role": "assistant", "content": reply, "caption": caption, "usage": usage})
    chat.prompt_tokens = usage["prompt_tokens"]
    save_chat(chat)


def _hits(excerpts) -> list[rag.Hit]:
    return [rag.Hit(text=t, file_name=f, distance=d) for f, t, d in excerpts or []]


def replay_history() -> None:
    messages = current_chat().messages
    for index, message in enumerate(messages):
        if message["role"] == "user":
            with turn("user", index), st.chat_message("user", avatar=USER_AVATAR):
                st.markdown(message["content"])
                render_attachments(message.get("files") or [])
        else:
            with turn("assistant", index), st.chat_message("assistant", avatar=BOT_AVATAR):
                st.markdown(message["content"].strip())
                if label := message.get("caption"):
                    st.caption(label)
                # The excerpts belong to the question this answers.
                render_sources(_hits(messages[index - 1].get("excerpts")))


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

def render_model_choice() -> str:
    if not can_use_big_model():
        st.caption(f"Model · `{SMALL.model}` on {SMALL.name}")
        return "small"

    status = big_status()
    options = ["small", "big"] if status == "ready" else ["small"]
    if status == "ready" and not st.session_state.get("big_was_ready", False):
        st.session_state[MODEL_CHOICE_KEY] = "big"
    st.session_state["big_was_ready"] = status == "ready"
    if status != "ready" and st.session_state.get(MODEL_CHOICE_KEY) == "big":
        st.session_state[MODEL_CHOICE_KEY] = "small"
    labels = {"small": backend_label(SMALL), "big": backend_label(BIG)}
    choice = st.selectbox("Chat model", options, format_func=labels.__getitem__, key=MODEL_CHOICE_KEY)
    if status == "warming":
        st.caption(f"{BIG.name} is warming up.")
    elif status != "ready":
        st.caption(f"{BIG.name} is unavailable.")
    if status in ("warming", "down"):
        st.button("Refresh model availability", on_click=_probe_big.clear)
    return choice


def render_sidebar(client):
    with st.sidebar:
        st.subheader("Documents")

        uploads = st.file_uploader(
            "Upload documents", type=list(FILE_TYPES), accept_multiple_files=True,
            help="PDF, Word (.docx), text or Markdown files. You can also drop them into the message box.",
        )
        if st.button("Process", use_container_width=True, disabled=not uploads):
            for name, chunks in index_files(uploads):
                st.success(f"{name} — {chunks} chunks")

        documents = _documents(client)
        # Filled at the end of the run, so files attached to a message in this
        # run are already listed. See chat_page.
        library = st.empty()

        st.divider()

        mode = st.radio(
            "Use documents",
            options=["Auto", "Always", "Never"],
            index=0,
            horizontal=True,
            help=(
                "Auto consults your library only when a passage is a close match "
                "for your message. Always forces retrieval every turn; Never turns "
                "it off entirely."
            ),
            disabled=not documents,
        )
        if not documents:
            mode = "Never"

        st.divider()

        st.button("New chat", use_container_width=True, on_click=_new_chat)
        # Filled at the end of the run, after a new answer has been saved, so
        # the list already includes it. See chat_page.
        recent = st.empty()

        model_choice = render_model_choice()
        # Vector search fails *silently* on a Weaviate server older than the
        # client expects (near_vector returns nothing at all, no error), so make
        # the server version visible rather than debuggable only from logs.
        try:
            st.caption(f"Weaviate · `{client.get_meta().get('version', '?')}`")
        except Exception:
            st.caption("Weaviate · `unreachable`")

    return mode, recent, library, model_choice


def _documents(client) -> list[str]:
    try:
        return rag.list_documents(client, WEAVIATE_CLASS_NAME, current_owner())
    except Exception as exc:
        st.error(f"Could not list documents: {exc}")
        return []


def render_library(client) -> None:
    documents = _documents(client)
    if not documents:
        st.caption("No documents yet — the assistant still answers normally.")
        return
    st.caption("In your library")
    for name in documents:
        row, remove = st.columns([5, 1])
        row.write(name)
        if remove.button("✕", key=f"rm_{name}", help=f"Remove {name}"):
            with st.spinner(f"Removing {name}…"):
                deleted = rag.delete_document(client, WEAVIATE_CLASS_NAME, name, current_owner())
            st.toast(f"Removed {name} ({deleted} chunks)")
            st.rerun()


def _new_chat() -> None:
    st.session_state.chat = Chat(owner=current_owner())


def _open_chat(chat_id) -> None:
    if current_chat().chat_id == chat_id:
        return
    try:
        chat = get_chat_store().load(current_owner(), chat_id)
    except Exception as exc:
        st.toast(f"Could not open that chat: {exc}", icon="⚠️")
        return
    if chat is None:
        st.toast("That chat no longer exists.", icon="⚠️")
        return
    if conversation.reopen_window(chat, REOPEN_KEEP_EXCHANGES):
        log.info("chat %s reopened from its summary at message %d of %d",
                 chat.chat_id, chat.window_start, chat.message_count)
    st.session_state.chat = chat


def _delete_chat(chat_id) -> None:
    try:
        get_chat_store().delete(current_owner(), chat_id)
    except Exception as exc:
        st.toast(f"Could not delete that chat: {exc}", icon="⚠️")
        return
    if current_chat().chat_id == chat_id:
        _new_chat()


def _pin_chat(chat_id, pinned: bool) -> None:
    try:
        if not get_chat_store().set_pinned(current_owner(), chat_id, pinned):
            st.toast(f"At most {CHAT_PINNED_MAX} chats can be pinned.", icon="📌")
    except Exception as exc:
        st.toast(f"Could not change the pin: {exc}", icon="⚠️")


def render_recent_chats() -> None:
    try:
        chats = get_chat_store().list_for(current_owner())
    except Exception as exc:
        st.caption(f"Recent chats are unavailable ({type(exc).__name__}).")
        return
    if not chats:
        return

    open_id = current_chat().chat_id
    pin_full = sum(c.pinned for c in chats) >= CHAT_PINNED_MAX
    # Every button here is a borderless "tertiary" one; the keys tell the
    # stylesheet which title is the open chat and which pins are on (see
    # html_templates, "Saved chats").
    with st.container(key="recent-chats"):
        for heading, group in (("Pinned", [c for c in chats if c.pinned]),
                               ("Recent chats", [c for c in chats if not c.pinned])):
            if group:
                st.caption(heading)
                for info in group:
                    _chat_row(info, info.chat_id == open_id, pin_full)


def _chat_row(info, is_open: bool, pin_full: bool) -> None:
    title, pin, remove = st.columns([6, 1, 1], gap="small", vertical_alignment="center")
    title.button(
        info.title, key=f"chat-{'current' if is_open else 'open'}-{info.chat_id}",
        on_click=_open_chat, args=(info.chat_id,), type="tertiary", help=info.title,
        use_container_width=True,
    )
    pin.button(
        "📌", key=f"chat-{'pinned' if info.pinned else 'pin'}-{info.chat_id}", on_click=_pin_chat,
        args=(info.chat_id, not info.pinned),
        type="tertiary",
        help="Unpin" if info.pinned else (
            f"At most {CHAT_PINNED_MAX} pinned chats" if pin_full else "Pin: keep this chat"),
        disabled=pin_full and not info.pinned,
    )
    remove.button(
        "✕", key=f"chat-rm-{info.chat_id}", on_click=_delete_chat, args=(info.chat_id,),
        type="tertiary", help="Delete this chat",
    )


# --------------------------------------------------------------------------
# Sign-in and access
# --------------------------------------------------------------------------

def render_landing() -> None:
    with st.container(key="welcome"):
        st.image(LOGO, width=76)
        st.markdown("#### Informatica")
        st.caption("A private assistant. Sign in with Google to request access.")
        if st.button("Sign in with Google", type="primary"):
            try:
                st.login()
            except Exception as exc:
                log.exception("sign-in is not configured")
                st.error(f"Sign-in is not available right now ({type(exc).__name__}).")


WAITING_TEXT = {
    Access.PENDING: "Your access request has been sent. You'll be able to use "
                    "Informatica once it's approved.",
    # Deliberately the same as pending: no need to tell someone they are blocked.
    Access.BLOCKED: "Your access request has been sent. You'll be able to use "
                    "Informatica once it's approved.",
    Access.UNVERIFIED: "Your Google account's email address isn't verified, so "
                       "access can't be requested with it.",
    Access.UNAVAILABLE: "Access can't be checked right now. Please try again in a "
                        "few minutes.",
}


def render_waiting(access: Access) -> None:
    with st.container(key="welcome"):
        st.image(LOGO, width=76)
        st.markdown(f"#### Hi {st.user.get('given_name') or st.user.get('name') or ''}".rstrip())
        st.caption(WAITING_TEXT[access])
        st.caption(f"Signed in as {st.user.get('email')}")
        st.button("Log out", on_click=st.logout)


def gate() -> Access:
    """Render the sign-in or waiting screen unless this visitor may use the app.

    Runs before anything touches Ollama or Weaviate, so an unapproved visitor
    cannot spend GPU time or read documents.
    """
    if not st.user.is_logged_in:
        render_landing()
        return Access.UNVERIFIED

    email = (st.user.get("email") or "").strip().lower()
    if st.session_state.get("user_email") != email:
        # A different account in the same browser session: start clean.
        st.session_state.pop("chat", None)
        st.session_state.pop("registered_for", None)
        st.session_state.pop(MODEL_CHOICE_KEY, None)
        st.session_state.pop("big_was_ready", None)
    st.session_state.user_email = email

    first_check = st.session_state.get("registered_for") != email
    access = check_access(
        email,
        bool(st.user.get("email_verified", False)),
        get_user_store,
        ADMIN_EMAIL,
        register=first_check,
        name=st.user.get("name"),
        picture=st.user.get("picture"),
        on_new_user=alert_new_user,
    )
    if first_check and access is not Access.UNAVAILABLE:
        st.session_state.registered_for = email

    if not access.allowed:
        render_waiting(access)
    return access


def render_account() -> None:
    with st.sidebar:
        st.caption(f"Signed in as {st.session_state.user_email}")
        st.button("Log out", on_click=st.logout, use_container_width=True)


# --------------------------------------------------------------------------
# Admin: access requests
# --------------------------------------------------------------------------

def _when(ts) -> str:
    return ts.strftime("%Y-%m-%d %H:%M") if ts else "never"


def _decide(email: str, status: str) -> None:
    get_user_store().set_status(email, status, ADMIN_EMAIL)
    if status == BLOCKED:
        # A blocked or revoked user's chats go with their access.
        try:
            get_chat_store().delete_all(email)
        except Exception:
            log.warning("could not delete the chats of %s", email, exc_info=True)
            st.toast(f"{email}: blocked, but their chats could not be deleted.", icon="⚠️")
    st.toast(f"{email}: {status}")


ADMIN_SECTIONS = [
    (PENDING, "Waiting for approval", [("Approve", APPROVED), ("Block", BLOCKED)]),
    (APPROVED, "Approved", [("Revoke", BLOCKED)]),
    (BLOCKED, "Blocked", [("Approve", APPROVED)]),
]


def admin_page() -> None:
    # Navigation only offers this page to the admin; check again anyway.
    if st.session_state.get("user_email") != ADMIN_EMAIL:
        st.error("Not allowed.")
        return

    st.markdown("#### Access requests")
    try:
        users = [u for u in get_user_store().list_all() if u.email != ADMIN_EMAIL]
    except Exception as exc:
        st.error(f"Cannot reach the user database: {exc}")
        return

    for status, heading, actions in ADMIN_SECTIONS:
        group = sorted(
            (u for u in users if u.status == status),
            key=lambda u: u.requested_at or u.last_login_at,
            reverse=True,
        )
        st.markdown(f"**{heading}** ({len(group)})")
        if not group:
            st.caption("Nobody here.")
            continue
        for user in group:
            with st.container(border=True):
                info, buttons = st.columns([3, 1])
                info.markdown(f"**{user.name or user.email}**  \n{user.email}")
                detail = f"Requested {_when(user.requested_at)} · last login {_when(user.last_login_at)}"
                if user.decided_at:
                    detail += f" · {status} {_when(user.decided_at)}"
                info.caption(detail)
                for label, new_status in actions:
                    buttons.button(
                        label,
                        key=f"{new_status}-{user.email}",
                        on_click=_decide,
                        args=(user.email, new_status),
                        use_container_width=True,
                        type="primary" if new_status == APPROVED else "secondary",
                    )


def pending_count() -> int:
    try:
        return sum(u.status == PENDING for u in get_user_store().list_all())
    except Exception:
        return 0


# --------------------------------------------------------------------------
# Chat page and entry point
# --------------------------------------------------------------------------

def chat_page() -> None:
    try:
        client = get_weaviate_client()
    except WeaviateConnectionError:
        st.error("Cannot reach the document database.", icon="🚨")
        st.caption(
            "The assistant needs Weaviate for document storage. "
            f"Tried `{WEAVIATE_URL}:{WEAVIATE_HTTP_PORT}`."
        )
        return

    mode, recent, library, model_choice = render_sidebar(client)

    # st.chat_input pins itself to the bottom wherever it is called, so reading
    # it first lets this run know a question is incoming and skip the greeting.
    submitted = st.chat_input(
        "Message Informatica…", accept_file="multiple", file_type=list(FILE_TYPES),
    )
    question = (submitted.text if submitted else "").strip()
    uploads = list(submitted.files) if submitted else []
    st.html(DISMISS_KEYBOARD_ON_SEND, unsafe_allow_javascript=True)

    # The greeting gets a slot of its own that every run writes, empty or not.
    # Without it, the first chat message takes over the greeting's position and
    # Streamlit leaves the greeting's old heading and caption inside it, faded,
    # until the whole answer has streamed.
    welcome = st.empty()
    if not current_chat().messages and not (question or uploads):
        # Keyed so the stylesheet can centre the whole block; see html_templates.
        with welcome.container(key="welcome"):
            st.image(LOGO, width=76)
            st.markdown("#### What can I help you with?")
            st.caption(
                "Ask me anything. Drop PDF, Word, text or Markdown files into the message box "
                "and I'll draw on them."
            )

    replay_history()

    if question:
        answer(question, mode, uploads, model_choice=model_choice)
    elif uploads:
        # Files without a message only go into the library.
        added = index_files(uploads)
        if added:
            st.toast("Added to your library: " + ", ".join(name for name, _ in added), icon="📎")

    with library.container():
        render_library(client)
    with recent.container():
        render_recent_chats()


def main() -> None:
    st.set_page_config(
        page_title="Informatica",
        page_icon=LOGO,
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.markdown(css, unsafe_allow_html=True)
    st.logo(LOGO)

    access = gate()
    if not access.allowed:
        return

    pages = [st.Page(chat_page, title="Chat", icon=":material/chat:", default=True)]
    if access is Access.ADMIN:
        waiting = pending_count()
        pages.append(st.Page(
            admin_page,
            title=f"Access requests ({waiting})" if waiting else "Access requests",
            icon=":material/group:",
            url_path="access-requests",
        ))
    try:
        start_summarizer(get_chat_store())
    except Exception:
        log.warning("summary thread not started", exc_info=True)  # retried next run

    page = st.navigation(pages)
    render_account()
    page.run()


if __name__ == "__main__":
    main()
