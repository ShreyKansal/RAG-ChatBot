import os
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import List, AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# OpenAI + Agents SDK
from openai import OpenAI
from agents import Agent, Runner, SQLiteSession, function_tool, set_trace_processors
from openai.types.responses import ResponseTextDeltaEvent
from langsmith.wrappers import OpenAIAgentsTracingProcessor
# Pinecone
from pinecone import Pinecone

# ---------- setup ----------
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "denefits")

openai_client = OpenAI(api_key=OPENAI_API_KEY)

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)
set_trace_processors([OpenAIAgentsTracingProcessor()])
# ---------- simple util logging ----------
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def log(*args):
    print("[AGENT]", *args, flush=True)

# ---------- JSON history (full turns) ----------
CONV_DIR = Path("conversations")
CONV_DIR.mkdir(exist_ok=True)

def history_path(conv_id: str) -> Path:
    return CONV_DIR / f"{conv_id}.json"

def load_history(conv_id: str) -> dict:
    p = history_path(conv_id)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    # keep schema minimal; legacy "summary" is intentionally removed here
    return {"conversation_id": conv_id, "messages": []}

def save_history(conv_id: str, data: dict):
    history_path(conv_id).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def append_message(conv_id: str, role: str, content: str):
    data = load_history(conv_id)
    data["messages"].append({"role": role, "content": content, "ts": now_iso()})
    save_history(conv_id, data)

def last_n_io_pairs(messages: List[dict], n_pairs: int = 5) -> List[dict]:
    # IO pair = user+assistant (2 msgs). We just need the last 10 msgs.
    take = n_pairs * 2
    return messages[-take:] if len(messages) > take else messages[:]

# ---------- SUMMARY (separate rolling file) ----------
def summary_path(conv_id: str) -> Path:
    return CONV_DIR / f"{conv_id}.summary.json"

def load_summary(conv_id: str) -> dict:
    p = summary_path(conv_id)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    # last_processed_index = index of the last message included in the summary (0-based), start at -1 (none)
    return {
        "conversation_id": conv_id,
        "summary": "",
        "last_processed_index": -1,
        "updated_at": now_iso()
    }

def save_summary(conv_id: str, data: dict):
    data["updated_at"] = now_iso()
    summary_path(conv_id).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def get_summary_text(conv_id: str) -> str:
    return load_summary(conv_id).get("summary", "")

# ---------- Rolling refresh helpers ----------
def need_checkpoint(total_messages: int, last_processed_index: int) -> bool:
    """
    Trigger a checkpoint after each 5 I/O pairs (10 messages) since last_processed_index.
    This function assumes we call it AFTER an assistant turn is appended.
    """
    # new messages since last processed
    new_count = total_messages - (last_processed_index + 1)
    # checkpoint on each multiple of 10 (5 pairs)
    return new_count >= 10

def slice_messages(messages: List[dict], start_index_inclusive: int) -> List[dict]:
    if start_index_inclusive < 0:
        start_index_inclusive = 0
    return messages[start_index_inclusive:]

def summarize_messages_block(msgs: List[dict]) -> str:
    """
    Summarize a block of messages into a concise chunk (4-6 sentences).
    """
    prompt = (
        "Summarize the following chat turns in 4-6 sentences. "
        "Capture goals, decisions, key facts, and any constraints. "
        "Be neutral, concise, and avoid redundancy.\n\n"
        + json.dumps(msgs, ensure_ascii=False)
    )
    resp = openai_client.responses.create(
        model="gpt-4o-mini",
        input=prompt,
    )
    return resp.output_text or ""

def merge_summaries(current_summary: str, new_slice_summary: str) -> str:
    """
    Rolling refresh: create a single concise summary that fuses current_summary + new_slice_summary.
    Keep it short (aim <= ~300 words), remove redundancy.
    """
    prompt = (
        "Combine the CURRENT SUMMARY and NEW SLICE SUMMARY into a single concise summary. "
        "Preserve all important information, remove repetition, keep it coherent and neutral. "
        "Aim to keep it under ~300 words.\n\n"
        f"CURRENT SUMMARY:\n{current_summary or '(empty)'}\n\n"
        f"NEW SLICE SUMMARY:\n{new_slice_summary}\n\n"
        "FINAL MERGED SUMMARY:"
    )
    resp = openai_client.responses.create(
        model="gpt-4o-mini",
        input=prompt,
    )
    return resp.output_text or (current_summary + ("\n\n" + new_slice_summary if new_slice_summary else ""))

def rolling_refresh_checkpoint(conv_id: str):
    """
    If >= 5 new I/O pairs (10 msgs) since last checkpoint, summarize that slice and rolling-merge.
    """
    hist = load_history(conv_id)
    msgs = hist.get("messages", [])
    total = len(msgs)

    summ = load_summary(conv_id)
    last_idx = summ.get("last_processed_index", -1)

    if not need_checkpoint(total, last_idx):
        return  # no-op

    # Summarize new slice (from last_idx+1 -> end)
    new_slice = slice_messages(msgs, last_idx + 1)
    if not new_slice:
        return

    slice_summary = summarize_messages_block(new_slice)
    merged = merge_summaries(summ.get("summary", ""), slice_summary)

    # Update summary file
    summ["summary"] = merged
    summ["last_processed_index"] = total - 1
    save_summary(conv_id, summ)
    log(f"[{conv_id}] Summary rolling refresh (checkpoint).")

def rolling_refresh_finalize(conv_id: str):
    """
    On /session/end: summarize any remaining unsummarized messages and rolling-merge once.
    """
    hist = load_history(conv_id)
    msgs = hist.get("messages", [])
    total = len(msgs)

    summ = load_summary(conv_id)
    last_idx = summ.get("last_processed_index", -1)

    # residual slice
    if total - (last_idx + 1) <= 0:
        return  # already up-to-date

    residual_slice = slice_messages(msgs, last_idx + 1)
    slice_summary = summarize_messages_block(residual_slice)
    merged = merge_summaries(summ.get("summary", ""), slice_summary)

    summ["summary"] = merged
    summ["last_processed_index"] = total - 1
    save_summary(conv_id, summ)
    log(f"[{conv_id}] Summary rolling refresh (finalize).")

# ---------- RAG tool ----------
@function_tool
def search_knowledge(query: str, top_k: int = 5) -> str:
    """
    Query Pinecone with an embedding of `query` and return a compact joined context.
    Assumes your vectors were inserted with metadata containing 'text' or 'chunk'.
    """
    emb = openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )
    vec = emb.data[0].embedding

    res = index.query(
        vector=vec,
        top_k=top_k,
        include_metadata=True
    )

    chunks: List[str] = []
    for m in (res.matches or []):
        md = m.metadata or {}
        text = md.get("text") or md.get("chunk") or ""
        if text:
            chunks.append(text.strip())
    return "\n\n".join(chunks[:top_k])

# ---------- Agent base instructions ----------
BASE_INSTRUCTIONS = (
    "You are a helpful chatbot. When a user asks anything that could require facts, "
    "first call `search_knowledge` to retrieve relevant context, then answer grounded in that context. "
    "Be concise and directly helpful."
)

def build_agent_with_summary_and_recent(conv_id: str) -> Agent:
    # 1) summary (rolling, separate file)
    summary = get_summary_text(conv_id)
    summary_block = f"\n\nConversation summary so far: {summary}" if summary else ""

    # 2) last 5 I/O pairs as recent context
    hist = load_history(conv_id)
    recent_turns = last_n_io_pairs(hist.get("messages", []), n_pairs=5)

    if recent_turns:
        # Format a compact recent context block (user/assistant lines)
        lines = []
        for m in recent_turns:
            role = m.get("role", "")
            content = (m.get("content") or "").strip()
            if role and content:
                lines.append(f"{role.title()}: {content}")
        recent_block = "\n\nRecent context (last 5 I/O pairs):\n" + "\n".join(lines)
    else:
        recent_block = ""

    instructions = BASE_INSTRUCTIONS + summary_block + recent_block

    return Agent(
        name="RAGBot",
        instructions=instructions,
        tools=[search_knowledge],
    )

# ---------- FastAPI ----------
app = FastAPI(title="Agents SDK + Pinecone (RAG)")

class ChatBody(BaseModel):
    conversation_id: str
    message: str

class SessionBody(BaseModel):
    conversation_id: str

def session_for(conversation_id: str) -> SQLiteSession:
    # persistent memory: one SQLite DB, keyed by conversation_id
    return SQLiteSession(session_id=conversation_id, db_path="sessions.db")

@app.get("/")
def root():
    return {"ok": True}

# -------- Non-streaming --------
@app.post("/chat")
async def chat(body: ChatBody):
    log(f"[{body.conversation_id}] USER:", body.message)
    append_message(body.conversation_id, "user", body.message)

    agent = build_agent_with_summary_and_recent(body.conversation_id)

    result = await Runner.run(
        starting_agent=agent,
        input=body.message,
        session=session_for(body.conversation_id),
    )
    text = result.final_output or ""

    log(f"[{body.conversation_id}] ASSISTANT:", text)
    append_message(body.conversation_id, "assistant", text)

    # rolling refresh checkpoint (every 5 I/O pairs)
    rolling_refresh_checkpoint(body.conversation_id)

    return JSONResponse({"output": text})

# -------- Streaming (SSE) --------
@app.post("/chat/stream")
async def chat_stream(body: ChatBody):
    log(f"[{body.conversation_id}] USER:", body.message)
    append_message(body.conversation_id, "user", body.message)

    agent = build_agent_with_summary_and_recent(body.conversation_id)

    async def gen() -> AsyncGenerator[str, None]:
        streamed = Runner.run_streamed(
            starting_agent=agent,
            input=body.message,
            session=session_for(body.conversation_id),
        )
        final_text_parts: List[str] = []

        async for event in streamed.stream_events():
            if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                delta = event.data.delta or ""
                if delta:
                    final_text_parts.append(delta)
                    print(delta, end="", flush=True)
                    yield f"data: {delta}\n\n"

        yield "event: done\ndata: [DONE]\n\n"
        print()

        final_text = "".join(final_text_parts)
        append_message(body.conversation_id, "assistant", final_text)

        # rolling refresh checkpoint (every 5 I/O pairs)
        rolling_refresh_checkpoint(body.conversation_id)

    return StreamingResponse(gen(), media_type="text/event-stream")

# -------- End session -> finalize residual summary --------
@app.post("/session/end")
async def end_session(body: SessionBody):
    conv_id = body.conversation_id
    rolling_refresh_finalize(conv_id)
    # return the up-to-date rolling summary for convenience
    return {"ok": True, **load_summary(conv_id)}

# -------- Read & reset history --------
@app.get("/history/{conversation_id}")
def get_history(conversation_id: str):
    return load_history(conversation_id)

@app.get("/summary/{conversation_id}")
def get_summary(conversation_id: str):
    return load_summary(conversation_id)

@app.post("/session/reset")
def reset_session(body: SessionBody):
    hp = history_path(body.conversation_id)
    if hp.exists():
        hp.unlink()
    sp = summary_path(body.conversation_id)
    if sp.exists():
        sp.unlink()
    log(f"[{body.conversation_id}] History and summary JSON removed.")
    return {"ok": True}
