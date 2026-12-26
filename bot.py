#!/usr/bin/env python3
"""Telegram AI/FAQ support bot demo.

Demo project, not client work.

- Answers from a local FAQ knowledge base (faq.json) using simple
  TF-IDF-like keyword matching. No third-party packages required.
- If the best match is below the confidence threshold, the question is
  logged for an admin and the user gets a handoff message.
- Optional OpenAI-compatible API fallback, configured only through
  environment variables. Without an API key it gracefully falls back
  to FAQ answers / admin handoff.

Run:
    TELEGRAM_BOT_TOKEN=... python3 bot.py

Optional environment variables:
    ADMIN_CHAT_ID        chat id that receives unanswered-question alerts
    FAQ_PATH             path to faq.json (default: faq.json next to bot.py)
    DB_PATH              SQLite log path (default: unanswered.db)
    CONFIDENCE_THRESHOLD minimum match score, 0..1 (default: 0.18)
    OPENAI_API_KEY       enables the optional LLM fallback
    OPENAI_BASE_URL      default https://api.openai.com/v1
    OPENAI_MODEL         default gpt-4o-mini

Never hardcode or commit tokens or API keys.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
STOPWORDS = {
    "a", "an", "the", "is", "are", "do", "does", "i", "you", "we", "me",
    "my", "your", "to", "of", "in", "on", "for", "and", "or", "can",
    "what", "how", "when", "where", "it", "this", "that", "with", "be",
}

HANDOFF_MESSAGE = (
    "I'm not fully sure about that one, so I've passed your question to "
    "an admin. You'll get a written reply here. Meanwhile, try /faq to "
    "see common topics."
)

NO_ADMIN_MESSAGE = (
    "I don't have an answer for that, and no admin is connected to this "
    "demo. Try /faq to see common topics."
)
ADMIN_REQUEST_MESSAGE = "I've passed your request to an admin."
GREETINGS = {"hi", "hello", "hey", "thanks", "thank you"}
NO_ANSWER = "NO_ANSWER"
MAX_QUESTION = 500
MAX_PER_WINDOW, WINDOW_SECONDS = 10, 600
_recent: dict = {}

HELP_TEXT = (
    "Demo support bot. Ask a question in plain text, or use:\n"
    "/faq - list common topics\n"
    "/help - show this help\n"
    "/admin - ask for a human admin"
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Crude plural stripping so that "prices" matches "price".
    words = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
             for w in words]
    return [w for w in words if w not in STOPWORDS]


class FaqIndex:
    """Tiny TF-IDF-like index over FAQ questions + keywords."""

    def __init__(self, entries: list[dict]):
        self.entries = entries
        self.docs: list[Counter] = []
        doc_freq: Counter = Counter()
        for entry in entries:
            text = entry.get("question", "") + " " + " ".join(entry.get("keywords", []))
            counts = Counter(tokenize(text))
            # Keywords are strong signals: weight them double.
            for kw in entry.get("keywords", []):
                for tok in tokenize(kw):
                    counts[tok] += 1
            self.docs.append(counts)
            for tok in counts:
                doc_freq[tok] += 1
        n = max(len(entries), 1)
        self.idf = {tok: math.log((n + 1) / (df + 1)) + 1.0 for tok, df in doc_freq.items()}

    def _vector(self, counts: Counter) -> dict[str, float]:
        return {tok: c * self.idf.get(tok, 1.0) for tok, c in counts.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(v * b.get(tok, 0.0) for tok, v in a.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: str) -> tuple[dict | None, float]:
        """Return (best entry or None, confidence 0..1)."""
        q_vec = self._vector(Counter(tokenize(query)))
        best_entry, best_score = None, 0.0
        for entry, counts in zip(self.entries, self.docs):
            score = self._cosine(q_vec, self._vector(counts))
            if score > best_score:
                best_entry, best_score = entry, score
        return best_entry, best_score


def load_faq(path: str | Path | None = None) -> list[dict]:
    faq_path = Path(path) if path else Path(os.environ.get("FAQ_PATH", BASE_DIR / "faq.json"))
    with open(faq_path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list) or not data:
        raise ValueError(f"FAQ file {faq_path} must contain a non-empty JSON list")
    return data


def log_unanswered(question: str, chat_id: int | str | None, score: float,
                   db_path: str | Path | None = None) -> None:
    path = str(db_path or os.environ.get("DB_PATH", BASE_DIR / "unanswered.db"))
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS unanswered ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "created_at TEXT DEFAULT CURRENT_TIMESTAMP, "
            "chat_id TEXT, question TEXT, best_score REAL)"
        )
        conn.execute(
            "INSERT INTO unanswered (chat_id, question, best_score) VALUES (?, ?, ?)",
            (str(chat_id) if chat_id is not None else None, question, score),
        )
        conn.commit()
    finally:
        conn.close()


def recent_unanswered(limit: int = 10, db_path: str | Path | None = None) -> list[tuple]:
    path = str(db_path or os.environ.get("DB_PATH", BASE_DIR / "unanswered.db"))
    if not Path(path).exists():
        return []
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS unanswered ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "created_at TEXT DEFAULT CURRENT_TIMESTAMP, "
            "chat_id TEXT, question TEXT, best_score REAL)"
        )
        return conn.execute(
            "SELECT created_at, chat_id, question, best_score "
            "FROM unanswered ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    finally:
        conn.close()


def llm_answer(question: str, faq_entries: list[dict]) -> str | None:
    """Optional OpenAI-compatible fallback. Returns None when unavailable."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    context = "\n".join(f"- {e['question']} {e['answer']}" for e in faq_entries)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": (
                "You are a support assistant. Answer briefly using only this FAQ "
                "knowledge base. If it does not cover the question, reply with "
                f"exactly {NO_ANSWER}.\n\nFAQ:\n{context}")},
            {"role": "user", "content": question},
        ],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"].strip()
        return None if not text or NO_ANSWER in text else text
    except (OSError, http.client.HTTPException, KeyError, IndexError,
            TypeError, AttributeError, ValueError):
        return None


def answer_question(question: str, index: FaqIndex, *,
                    threshold: float | None = None,
                    chat_id: int | str | None = None,
                    db_path: str | Path | None = None,
                    use_llm: bool = True) -> dict:
    """Answer one free-text question.

    Returns {"text", "source": "faq"|"llm"|"handoff", "score", "faq_id"}.
    """
    if threshold is None:
        threshold = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.18"))
    entry, score = index.search(question)
    if entry is not None and score >= threshold:
        return {"text": entry["answer"], "source": "faq",
                "score": score, "faq_id": entry.get("id")}
    if use_llm:
        text = llm_answer(question, index.entries)
        if text:
            return {"text": text, "source": "llm", "score": score, "faq_id": None}
    log_unanswered(question, chat_id, score, db_path=db_path)
    return {"text": HANDOFF_MESSAGE, "source": "handoff",
            "score": score, "faq_id": entry.get("id") if entry else None}


def allow(chat_id, now: float | None = None) -> bool:
    """Per-chat limit: protects the admin from spam and the API bill."""
    now = time.monotonic() if now is None else now
    hits = [t for t in _recent.get(chat_id, []) if now - t < WINDOW_SECONDS]
    allowed = len(hits) < MAX_PER_WINDOW
    if allowed:
        hits.append(now)
    _recent[chat_id] = hits
    return allowed


def respond(text: str, index: FaqIndex, *,
            chat_id: int | str | None = None,
            admin_chat_id: str | None = None,
            db_path: str | Path | None = None) -> tuple[str, bool]:
    """Return (reply, whether the admin must be alerted)."""
    text = (text or "").strip()[:MAX_QUESTION]
    command = text.split()[0].lower().split("@")[0] if text.startswith("/") else ""
    is_admin = bool(admin_chat_id) and str(chat_id) == str(admin_chat_id)
    if command == "/start":
        return "Hi! " + HELP_TEXT, False
    if command == "/help" or not text:
        return HELP_TEXT, False
    if command == "/faq":
        topics = "\n".join(f"• {e['question']}" for e in index.entries)
        return "Common topics — just ask in plain text:\n" + topics, False
    if command == "/admin" and is_admin:
        rows = recent_unanswered(db_path=db_path)
        if not rows:
            return "No unanswered questions logged yet.", False
        lines = [f"[{r[0]}] chat {r[1]} (score {r[3]:.2f}): {r[2][:200]}" for r in rows]
        return ("Recent unanswered questions:\n" + "\n".join(lines))[:4000], False
    if text.lower().strip(" !.") in GREETINGS:
        return "Hi! Ask me a question, or send /faq.", False
    if not allow(chat_id):
        return "Too many messages. Please try again in a few minutes.", False
    if command == "/admin":
        log_unanswered(text, chat_id, 0.0, db_path=db_path)
        if not admin_chat_id:
            return NO_ADMIN_MESSAGE, False
        return ADMIN_REQUEST_MESSAGE, True
    result = answer_question(text, index, chat_id=chat_id, db_path=db_path)
    if result["source"] != "handoff":
        return result["text"], False
    if not admin_chat_id:
        return NO_ADMIN_MESSAGE, False
    return result["text"], True


def handle_message(text: str, index: FaqIndex, **kwargs) -> str:
    return respond(text, index, **kwargs)[0]


# --- Minimal Telegram long-polling (standard library only) ---

def telegram_call(token: str, method: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/{method}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=40) as resp:
        return json.loads(resp.read().decode("utf-8"))


def send(token: str, chat_id: int | str, text: str) -> None:
    telegram_call(token, "sendMessage", {"chat_id": chat_id, "text": text[:4000]})


def process(token: str, update: dict, index: FaqIndex,
            admin_chat_id: str | None) -> None:
    message = update.get("message") or {}
    chat = message.get("chat") or {}
    chat_id, text = chat.get("id"), message.get("text", "")
    if chat_id is None or not text or chat.get("type", "private") != "private":
        return
    # Admin answers a customer with: /reply <chat_id> <message>
    if admin_chat_id and str(chat_id) == admin_chat_id:
        match = re.match(r"/reply\s+(\d+)\s+(.+)", text, re.DOTALL)
        if match:
            send(token, match[1], "Admin: " + match[2])
            send(token, chat_id, "Sent.")
            return
    reply, alert = respond(text, index, chat_id=chat_id,
                           admin_chat_id=admin_chat_id)
    # Alert first, so a customer who blocked the bot can't stop it.
    if alert:
        try:
            send(token, admin_chat_id,
                 f"Question from chat {chat_id}: {text[:MAX_QUESTION]}\n\n"
                 f"Answer with: /reply {chat_id} your message")
        except (OSError, ValueError) as exc:
            print(f"Admin alert failed: {exc}", file=sys.stderr)
    send(token, chat_id, reply)


def main() -> int:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("Set TELEGRAM_BOT_TOKEN in the environment first.", file=sys.stderr)
        return 1
    index = FaqIndex(load_faq())
    admin_chat_id = os.environ.get("ADMIN_CHAT_ID", "").strip() or None
    offset = 0
    print("Demo FAQ bot running. Ctrl+C to stop.")
    while True:
        try:
            data = telegram_call(token, "getUpdates",
                                 {"offset": offset, "timeout": 30})
            for update in data.get("result", []):
                offset = update["update_id"] + 1
                try:
                    process(token, update, index, admin_chat_id)
                except Exception as exc:  # one bad update must not stop the rest
                    print(f"Update failed: {exc!r}", file=sys.stderr)
        except KeyboardInterrupt:
            return 0
        except (OSError, ValueError) as exc:
            print(f"Polling error: {exc}", file=sys.stderr)
            time.sleep(3)


if __name__ == "__main__":
    raise SystemExit(main())
