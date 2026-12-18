#!/usr/bin/env python3
"""EDITH core: talk, remember, retrieve lessons, track outcomes, and leave room to grow.

Standard library only. The AI model lives behind a replaceable Provider.

Provider settings come from environment variables, or from an optional file
OUTSIDE the repository (default ~/.config/edith/provider.env, KEY=VALUE lines):

    EDITH_API_URL    full chat-completions URL (OpenAI-compatible by default)
    EDITH_API_KEY    credential (never stored in the repo)
    EDITH_MODEL      model name
"""
import json
import math
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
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


# ---------- secrets ----------

_SECRET_PATTERNS = [
    (re.compile(r"\b(?:sk|pk|gsk|ghp|github_pat|xox[abp])[-_][A-Za-z0-9_\-]{16,}"), "[redacted]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"), "[redacted]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-]{16,}"), r"\1 [redacted]"),
    (re.compile(r"(?i)\b(api[_-]?key|token|secret|password)(\s*[=:]\s*)\S{8,}"), r"\1\2[redacted]"),
]


def redact(text, secrets=(), patterns=True):
    """Remove the configured API key and (optionally) common key-like strings."""
    for s in secrets:
        if s and len(s) >= 6:
            text = text.replace(s, "[redacted]")
    if patterns:
        for rx, rep in _SECRET_PATTERNS:
            text = rx.sub(rep, text)
    return text


# ---------- memory: state ----------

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


# ---------- memory: lessons ----------
#
# lessons.md stays a plain bullet list. Old lines ("- text" or "- [date] text")
# still work and count as "unverified". Newer lines look like:
#
#   - [2026-12-17] [#7] [success] [checked: 2026-12-18] [src: owner] [task: ...] text
#
# Optional tags: [task: ...] context when saved, [note: ...] outcome note,
# [replaces #N] / [replaced by #N] for corrections. Words like #termux in the
# text act as topics (they are searched like any other word).
# Lines without a [#N] tag get an id by position; the id is written into the
# file only when you /mark or /correct that line.

STATUSES = ("unverified", "success", "failed", "outdated")
STATUS_LABEL = {"unverified": "unverified", "success": "verified OK",
                "failed": "FAILED", "outdated": "OUTDATED"}
STATUS_WEIGHT = {"success": 1.3, "unverified": 1.0, "failed": 1.0, "outdated": 0.3}
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ID = re.compile(r"#(\d+)")

# Burmese letters/marks/digits (without the two sentence punctuation marks).
_BURMESE_RUN = re.compile("[\u1000-\u1049\u104c-\u109f\uaa60-\uaa7f\ua9e0-\ua9ff]+")
_WORD = re.compile(r"[^\W_]{3,}")

_EN_STOP = set("""the and for are but not you your with this that from have has had was were
will would can could should its it's into onto about then than them they their what when where
which who how why does did done just also any all some more most very too out off over under
again here there been being use using used get got make made need needs want like please
let say tell show give take put one two""".split())

# Common Burmese particles/endings. They are removed as search terms, and any
# term that still appears in most lessons is down-weighted by the IDF score.
_MY_PARTICLES = ["သည်", "တယ်", "မည်", "မယ်", "ပါသည်", "ပါတယ်", "ပါမည်", "ပါမယ်",
                 "လည်း", "တွင်", "အတွက်", "ကြောင့်", "နှင့်", "သော", "တဲ့", "သည့်",
                 "ပြီး", "ရဲ့", "မှာ", "ကို", "နဲ့", "ဖြင့်", "၏", "၌", "လား",
                 "လဲ", "တာ", "ပါ", "မှ", "က", "ပဲ", "တော့", "ပေါ့", "ရင်", "လို့"]
_MY_STOP = set()
for _p in _MY_PARTICLES:
    if len(_p) < 3:
        _MY_STOP.add(_p)
    else:
        _MY_STOP.update(_p[i:i + 3] for i in range(len(_p) - 2))
        _MY_STOP.add(_p)


def today():
    return datetime.now().strftime("%Y-%m-%d")


def disp(s):
    """Make text safe to print even if the file held invalid UTF-8 bytes."""
    return s.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def _stem(w):
    for suf in ("ing", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def _is_my(term):
    return bool(_BURMESE_RUN.match(term[0]))


def terms(text):
    """Search terms for English and Burmese, no dictionaries needed.

    English: lowercase words of 3+ characters, stop words dropped, light stemming.
    Burmese has no spaces between words, so each run is split into overlapping
    3-character pieces (shorter runs are kept whole); particles are dropped.
    """
    text = unicodedata.normalize("NFC", text).lower()
    out = set()
    for run in _BURMESE_RUN.findall(text):
        if len(run) < 3:
            if run not in _MY_STOP:
                out.add(run)
        else:
            out.update(g for g in (run[i:i + 3] for i in range(len(run) - 2))
                       if g not in _MY_STOP)
    for w in _WORD.findall(_BURMESE_RUN.sub(" ", text)):
        if w not in _EN_STOP:
            out.add(_stem(w))
    return out


def _clean_val(s):
    return re.sub(r"\s+", " ", s.replace("[", "(").replace("]", ")")).strip()


def _read_lines():
    """Raw lines of lessons.md ([] if missing). Invalid bytes are preserved."""
    try:
        return LESSONS_FILE.read_text(
            encoding="utf-8", errors="surrogateescape").split("\n")
    except FileNotFoundError:
        return []


def _write_lines(lines):
    tmp = LESSONS_FILE.with_name(LESSONS_FILE.name + ".tmp")
    LESSONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
        f.write("\n".join(lines))
    tmp.replace(LESSONS_FILE)


def _parse_line(i, line):
    s = line.strip()
    if not s.startswith(("- ", "* ")):
        return None
    rest = s[2:].strip()
    r = {"line": i, "id": None, "date": "", "status": "unverified", "checked": "",
         "src": "", "task": "", "note": "", "replaces": None, "replaced_by": None}
    while rest.startswith("["):
        end = rest.find("]")
        if end < 0:
            break
        tag = rest[1:end].strip()
        low = tag.lower()
        m = _ID.fullmatch(tag)
        if _DATE.fullmatch(tag):
            r["date"] = tag
        elif m:
            r["id"] = int(m.group(1))
        elif low in STATUSES:
            r["status"] = low
        elif low.startswith("checked:") and _DATE.fullmatch(tag[8:].strip()):
            r["checked"] = tag[8:].strip()
        elif low.startswith(("src:", "task:", "note:")):
            k, v = tag.split(":", 1)
            r[k.lower()] = v.strip()
        elif low.startswith("replaces ") and _ID.fullmatch(tag[9:].strip()):
            r["replaces"] = int(tag[10:].strip())
        elif low.startswith("replaced by ") and _ID.fullmatch(tag[12:].strip()):
            r["replaced_by"] = int(tag[13:].strip())
        else:
            break
        rest = rest[end + 1:].lstrip()
    if not rest:
        return None
    r["text"] = rest
    return r


def parse_lessons(lines):
    recs = [r for r in (_parse_line(i, ln) for i, ln in enumerate(lines)) if r]
    seen = set()
    for r in recs:                      # a duplicated explicit id is treated as untagged
        if r["id"] in seen:
            r["id"] = None
        elif r["id"] is not None:
            seen.add(r["id"])
    n = 0
    for r in recs:                      # untagged lines: next free number, by position
        if r["id"] is None:
            n += 1
            while n in seen:
                n += 1
            r["id"] = n
            seen.add(n)
    return recs


def load_lessons():
    try:
        return parse_lessons(_read_lines())
    except OSError as e:
        print("[warn] cannot read lessons file: %s" % e)
        return []


def _next_id(recs):
    return max((r["id"] for r in recs), default=0) + 1


def format_record(r):
    tags = []
    if r["date"]:
        tags.append(r["date"])
    tags += ["#%d" % r["id"], r["status"]]
    if r["checked"]:
        tags.append("checked: " + r["checked"])
    if r["src"]:
        tags.append("src: " + _clean_val(r["src"]))
    if r["task"]:
        tags.append("task: " + _clean_val(r["task"]))
    if r["replaces"]:
        tags.append("replaces #%d" % r["replaces"])
    if r["replaced_by"]:
        tags.append("replaced by #%d" % r["replaced_by"])
    if r["note"]:
        tags.append("note: " + _clean_val(r["note"]))
    return "- " + " ".join("[%s]" % t for t in tags) + " " + r["text"]


def _new_record(recs, text, task, secrets, replaces=None):
    clean = redact(" ".join(text.split()), secrets)
    rec = {"line": -1, "id": _next_id(recs), "date": today(), "status": "unverified",
           "checked": "", "src": "owner",
           "task": redact(" ".join(str(task or "").split()), secrets)[:80],
           "note": "", "replaces": replaces, "replaced_by": None, "text": clean}
    return rec, clean != " ".join(text.split())


def _find(recs, lid):
    return next((r for r in recs if r["id"] == lid), None)


def add_lesson(text, task="", secrets=()):
    """Append a new lesson (always 'unverified'). Returns (record, was_redacted)."""
    lines = _read_lines()
    rec, redacted = _new_record(parse_lessons(lines), text, task, secrets)
    LESSONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LESSONS_FILE, "a", encoding="utf-8", errors="surrogateescape") as f:
        if lines and lines[-1] != "":
            f.write("\n")
        f.write(format_record(rec) + "\n")
    return rec, redacted


def mark_lesson(lid, status, note="", secrets=()):
    """Record an outcome. success/failed are stamped with today's date."""
    lines = _read_lines()
    r = _find(parse_lessons(lines), lid)
    if r is None:
        return None
    r["status"] = status
    r["checked"] = today() if status in ("success", "failed") else ""
    if note:
        r["note"] = redact(note, secrets)
    lines[r["line"]] = format_record(r)
    _write_lines(lines)
    return r


def correct_lesson(lid, text, task="", secrets=()):
    """Add a corrected lesson; the old one stays in the file, marked outdated."""
    lines = _read_lines()
    recs = parse_lessons(lines)
    old = _find(recs, lid)
    if old is None:
        return None
    new, _ = _new_record(recs, text, task, secrets, replaces=lid)
    old["status"], old["checked"], old["replaced_by"] = "outdated", "", new["id"]
    lines[old["line"]] = format_record(old)
    if lines and lines[-1] == "":
        lines.insert(len(lines) - 1, format_record(new))
    else:
        lines.append(format_record(new))
    _write_lines(lines)
    return new


def search_lessons(query, limit=MAX_LESSONS, include_outdated=False):
    """Rank saved lessons for a query. Only the top few records are returned.

    Score = sum of IDF weights of shared terms (rare terms count more, terms
    found in most lessons count little), times a status weight so verified
    successes rank first. A hit needs one English word, or two Burmese pieces,
    so a single shared particle or syllable is never enough.
    """
    recs = load_lessons()
    q = terms(query)
    if not q or not recs:
        return []
    docs = [terms(r["text"] + " " + r["task"]) for r in recs]
    df = Counter()
    for d in docs:
        df.update(d)
    n = len(recs)
    hits = []
    for r, d in zip(recs, docs):
        if r["status"] == "outdated" and not include_outdated:
            continue
        m = q & d
        my = sum(1 for t in m if _is_my(t))
        if not (len(m) - my) and my < 2:
            continue
        score = sum(math.log(1 + n / df[t]) for t in m) * STATUS_WEIGHT[r["status"]]
        hits.append((score, r["id"], r))
    hits.sort(key=lambda h: (-h[0], -h[1]))
    return [h[2] for h in hits[:limit]]


def show_lesson(r, width=110):
    t = disp(r["text"])
    if len(t) > width:
        t = t[:width - 1] + "…"
    return "#%d [%s] %s" % (r["id"], STATUS_LABEL[r["status"]], t)


def lesson_context(recs):
    out = []
    for r in recs:
        label = {"success": "verified, it worked", "failed": "tried and FAILED",
                 "unverified": "unverified"}.get(r["status"], r["status"])
        line = "- #%d (%s) %s" % (r["id"], label, disp(r["text"])[:MAX_LESSON_CHARS])
        if r["note"]:
            line += " Note: " + disp(r["note"])[:150]
        out.append(line)
    return "\n".join(out)


def build_messages(history, user_text, state, lessons=(), secrets=()):
    system = SYSTEM_PROMPT
    if state.get("current_task"):
        system += "\nCurrent task: %s" % state["current_task"]
    if lessons:
        system += ("\nSaved lessons that may be relevant. Unverified or old ones can be "
                   "wrong: prefer verified ones and say when you rely on an unverified one.\n"
                   + lesson_context(lessons))
    msgs = [{"role": "system", "content": redact(system, secrets)}]
    msgs += history[-2 * HISTORY_TURNS:]
    msgs.append({"role": "user", "content": redact(user_text, secrets, patterns=False)})
    return msgs


# ---------- terminal interface ----------

HELP = """Commands:
  /task <text>    set the current task (saved in memory/state.json)
  /task           show the current task;  /task clear  to remove it
  /lesson <text>  save a lesson (starts as 'unverified'; #tags are optional topics)
  /lessons [text] search saved lessons, or list the latest 10
  /mark <id> <success|failed|unverified|outdated> [note]
                  record what actually happened when you tried a lesson
  /correct <id> <new text>
                  add a corrected lesson; the old one is kept and marked outdated
  /help           this help
  /quit           leave
Anything else is sent to the AI provider."""

LESSON_COMMANDS = ("/lesson", "/lessons", "/mark", "/correct")


def _parse_id(tok):
    m = re.fullmatch(r"#?(\d+)", tok)
    return int(m.group(1)) if m else None


def handle_lesson_command(cmd, arg, state, secrets):
    task = state.get("current_task") or ""
    if cmd == "/lesson":
        if not arg:
            print("usage: /lesson <text>")
            return
        rec, redacted = add_lesson(arg, task, secrets)
        print("lesson #%d saved (unverified). After trying it: /mark %d success|failed"
              % (rec["id"], rec["id"]))
        if redacted:
            print("[note] something that looked like a secret was removed before saving.")
    elif cmd == "/lessons":
        if arg:
            recs, title = search_lessons(arg, 10, include_outdated=True), "matches"
        else:
            recs, title = sorted(load_lessons(), key=lambda r: -r["id"])[:10], "latest"
        if not recs:
            print("no lessons found." if arg else "no lessons saved yet.")
        else:
            print("%s:" % title)
            for r in recs:
                print("  " + show_lesson(r))
    elif cmd == "/mark":
        parts = arg.split(None, 2)
        lid = _parse_id(parts[0]) if parts else None
        status = parts[1].lower() if len(parts) > 1 else ""
        if lid is None or status not in STATUSES:
            print("usage: /mark <id> <success|failed|unverified|outdated> [note]")
            return
        r = mark_lesson(lid, status, parts[2] if len(parts) > 2 else "", secrets)
        print("marked: " + show_lesson(r) if r else "no lesson with id %d." % lid)
    elif cmd == "/correct":
        parts = arg.split(None, 1)
        lid = _parse_id(parts[0]) if parts else None
        if lid is None or len(parts) < 2:
            print("usage: /correct <id> <new text>")
            return
        new = correct_lesson(lid, parts[1], task, secrets)
        if new:
            print("lesson #%d marked outdated; corrected lesson saved as #%d (unverified)."
                  % (lid, new["id"]))
        else:
            print("no lesson with id %d." % lid)


def main():
    cfg = load_config()
    provider, missing = make_provider(cfg)
    secrets = tuple(s for s in (cfg.get("EDITH_API_KEY", ""),) if s)
    state = load_state()
    history = []
    saved = state.get("current_task")
    if isinstance(saved, str) and redact(saved, secrets) != saved:
        print("[warn] the saved task looks like it contains a secret (it is hidden from "
              "the AI). Re-enter it with /task to replace it; the file was not changed.")

    print("EDITH awake. Type /help for commands.")
    if provider is None:
        print("[config] Provider not configured (missing: %s)." % ", ".join(missing))
        print("         Set them as environment variables or in %s" % CONFIG_FILE)
        print("         You can still use /task, /lesson, /lessons, /mark, /correct and /help.")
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
                print("task:", redact(str(state.get("current_task") or "(none)"), secrets))
                continue
            clean = None if arg == "clear" else redact(arg, secrets)
            try:
                state["current_task"] = clean
                save_state(state)
            except OSError as e:
                print("[memory error] %s" % e)
                continue
            print("task cleared." if clean is None else "task saved.")
            if clean is not None and clean != arg:
                print("[note] something that looked like a secret was removed before saving.")
            continue
        if cmd in LESSON_COMMANDS:
            try:
                handle_lesson_command(cmd, arg, state, secrets)
            except OSError as e:
                print("[memory error] %s" % e)
            continue
        if cmd.startswith("/"):
            print("unknown command; try /help")
            continue

        lessons = search_lessons(line + " " + str(state.get("current_task") or ""))
        if provider is None:
            print("[no provider] Not answered: no AI provider is configured, "
                  "so nothing was sent or done.")
            if lessons:
                print("Saved lessons that may relate:")
                for r in lessons:
                    print("  " + show_lesson(r))
            continue
        try:
            reply = provider.chat(build_messages(history, line, state, lessons, secrets))
        except ProviderError as e:
            print("[provider error] %s" % redact(str(e), secrets))
            continue
        print("\nedith> " + reply)
        history += [{"role": "user", "content": redact(line, secrets, patterns=False)},
                    {"role": "assistant", "content": redact(reply, secrets, patterns=False)}]
        history = history[-2 * HISTORY_TURNS:]


if __name__ == "__main__":
    sys.exit(main())
