#!/usr/bin/env python3
"""EDITH birth core: talk, remember a little, and leave room to grow.

Standard library only. The AI model lives behind a replaceable Provider.

Provider settings come from environment variables, or from an optional file
OUTSIDE the repository (default ~/.config/edith/provider.env, KEY=VALUE lines):

    EDITH_API_URL    full chat-completions URL (OpenAI-compatible by default)
    EDITH_API_KEY    credential (never stored in the repo)
    EDITH_MODEL      model name
"""
import json
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = ROOT / "memory" / "state.json"
LESSONS_FILE = ROOT / "memory" / "lessons.md"
# WORKSPACE is reserved for future experiments. Nothing here runs files from it.
WORKSPACE = ROOT / "workspace"

CONFIG_FILE = Path(os.environ.get(
    "EDITH_CONFIG", Path.home() / ".config" / "edith" / "provider.env"))
HISTORY_TURNS = 6      # recent exchanges kept in RAM only
MAX_LESSONS = 3        # lessons injected per request
MAX_LESSON_CHARS = 300

SYSTEM_PROMPT = (
    "You are EDITH, a small, young assistant that is learning to grow. "
    "Be honest about what you do not know. Be concise."
)


# ---------- configuration ----------

def load_config():
    cfg = {}
    try:
        for line in CONFIG_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    for k in ("EDITH_API_URL", "EDITH_API_KEY", "EDITH_MODEL"):
        if os.environ.get(k):
            cfg[k] = os.environ[k]
    return cfg


# ---------- providers (replaceable) ----------

class ProviderError(Exception):
    pass


def _content_to_text(content):
    """Turn a message 'content' value into plain text; '' if it has none."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):  # list of parts, e.g. [{"type":"text","text":"..."}]
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
        return "".join(parts).strip()
    return ""


def extract_text(data):
    """Pull reply text out of a provider response, or raise ProviderError."""
    if not isinstance(data, dict):
        raise ProviderError("unexpected response format from provider")
    err = data.get("error")
    if err:
        msg = err.get("message") if isinstance(err, dict) else err
        raise ProviderError("provider reported an error: %s" % str(msg)[:200])
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ProviderError("response has no choices")
    first = choices[0]
    msg = first.get("message")
    text = _content_to_text(msg.get("content")) if isinstance(msg, dict) else ""
    if not text and isinstance(first.get("text"), str):  # legacy completion style
        text = first["text"].strip()
    if not text:
        raise ProviderError("response contained no text (empty, refused, or non-text content)")
    return text


class OpenAICompatProvider:
    """Works with any OpenAI-style /chat/completions endpoint.

    To support another API, write a class with the same chat(messages) -> str
    method and return it from make_provider().
    """

    def __init__(self, url, key, model, timeout=60):
        self.url, self.key, self.model, self.timeout = url, key, model, timeout

    def chat(self, messages):
        body = json.dumps({"model": self.model, "messages": messages}).encode()
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(self.url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            return extract_text(data)
        except urllib.error.HTTPError as e:
            hint = {401: "check your API key", 403: "access denied",
                    404: "check EDITH_API_URL / model name",
                    429: "rate limit or free quota reached"}.get(e.code, "")
            raise ProviderError("HTTP %d %s" % (e.code, hint))
        except urllib.error.URLError as e:
            raise ProviderError("connection failed: %s" % e.reason)
        except (TimeoutError, OSError) as e:
            raise ProviderError("network error: %s" % e)
        except ValueError:
            raise ProviderError("provider did not return valid JSON")


def make_provider(cfg):
    missing = [k for k in ("EDITH_API_URL", "EDITH_MODEL") if not cfg.get(k)]
    if missing:
        return None, missing
    return OpenAICompatProvider(
        cfg["EDITH_API_URL"], cfg.get("EDITH_API_KEY", ""), cfg["EDITH_MODEL"]), []


# ---------- memory ----------

def load_state():
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        print("[warn] memory/state.json is not an object; using empty state.")
    except FileNotFoundError:
        pass
    except (ValueError, OSError):
        print("[warn] memory/state.json unreadable; using empty state "
              "(file left untouched until you change state).")
    return {}


def save_state(state):
    state["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    tmp.replace(STATE_FILE)


# Burmese script blocks: Myanmar, Myanmar Extended-A, Extended-B.
_BURMESE_RUN = re.compile("[\u1000-\u109f\uaa60-\uaa7f\ua9e0-\ua9ff]+")
_LATIN_WORD = re.compile(r"[a-z0-9]{3,}")


def _words(text):
    """Search terms for English and Burmese, no dictionaries needed.

    English: lowercase words of 3+ letters/digits.
    Burmese has no spaces between words, so each Burmese run is split into
    overlapping 3-character pieces (a run shorter than 3 is kept whole).
    """
    text = unicodedata.normalize("NFC", text).lower()
    terms = set(_LATIN_WORD.findall(text))
    for run in _BURMESE_RUN.findall(text):
        if len(run) < 3:
            terms.add(run)
        else:
            terms.update(run[i:i + 3] for i in range(len(run) - 2))
    return terms


def relevant_lessons(query, limit=MAX_LESSONS):
    """Pick the few lessons that share words with the query. Nothing else is loaded."""
    try:
        lines = LESSONS_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    q = _words(query)
    scored = []
    for ln in lines:
        ln = ln.strip()
        if not ln.startswith(("-", "*")):
            continue
        score = len(q & _words(ln))
        if score:
            scored.append((score, ln[:MAX_LESSON_CHARS]))
    scored.sort(key=lambda t: -t[0])
    return [ln for _, ln in scored[:limit]]


def add_lesson(text):
    LESSONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d")
    with LESSONS_FILE.open("a", encoding="utf-8") as f:
        f.write("\n- [%s] %s\n" % (stamp, text.strip()))


def build_messages(history, user_text, state):
    system = SYSTEM_PROMPT
    if state.get("current_task"):
        system += "\nCurrent task: %s" % state["current_task"]
    lessons = relevant_lessons(user_text)
    if lessons:
        system += "\nRelevant lessons:\n" + "\n".join(lessons)
    msgs = [{"role": "system", "content": system}]
    msgs += history[-2 * HISTORY_TURNS:]
    msgs.append({"role": "user", "content": user_text})
    return msgs


# ---------- terminal interface ----------

HELP = """Commands:
  /task <text>    set the current task (saved in memory/state.json)
  /task           show the current task;  /task clear  to remove it
  /lesson <text>  save a lesson in memory/lessons.md
  /help           this help
  /quit           leave
Anything else is sent to the AI provider."""


def main():
    cfg = load_config()
    provider, missing = make_provider(cfg)
    state = load_state()
    history = []

    print("EDITH awake. Type /help for commands.")
    if provider is None:
        print("[config] Provider not configured (missing: %s)." % ", ".join(missing))
        print("         Set them as environment variables or in %s" % CONFIG_FILE)
        print("         You can still use /task, /lesson and /help.")
    elif not cfg.get("EDITH_API_KEY"):
        print("[config] No EDITH_API_KEY set; sending requests without credentials.")

    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEDITH sleeping.")
            return 0
        if not line:
            continue

        parts = line.split(None, 1)
        cmd = parts[0]
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd in ("/quit", "/exit"):
            print("EDITH sleeping.")
            return 0
        if cmd == "/help":
            print(HELP)
            continue
        if cmd == "/task":
            if not arg:
                print("task:", state.get("current_task") or "(none)")
            else:
                state["current_task"] = None if arg == "clear" else arg
                save_state(state)
                print("task saved." if arg != "clear" else "task cleared.")
            continue
        if cmd == "/lesson":
            if arg:
                add_lesson(arg)
                print("lesson saved.")
            else:
                print("usage: /lesson <text>")
            continue
        if line.startswith("/"):
            print("unknown command; try /help")
            continue

        if provider is None:
            print("[config] Cannot reach an AI: provider not configured.")
            continue
        try:
            reply = provider.chat(build_messages(history, line, state))
        except ProviderError as e:
            print("[provider error] %s" % e)
            continue
        print("\nedith> " + reply)
        history += [{"role": "user", "content": line},
                    {"role": "assistant", "content": reply}]
        history = history[-2 * HISTORY_TURNS:]


if __name__ == "__main__":
    sys.exit(main())
