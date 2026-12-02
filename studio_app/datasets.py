"""Modular dataset builder supporting all 6 source types, pinned/latest modes, and ASCII normalization."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

import prepare_data
from .config import CACHE_DIR, DATASETS_DIR, REPO_DIR, sanitize_name

SEP = "\n\n\n"
USER_AGENT = "miniGPT-Studio/1.0 (https://github.com/KngGoldeneye/mini-gpt)"

ProgressCB = Callable[[str, int], None]

_ASCII_TRANS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2013": "-",
    "\u2014": "--",
    "\u2015": "--",
    "\u2212": "-",
    "\u2026": "...",
    "\u2022": "-",
    "\u00b7": "-",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
    "\u00d7": "x",
    "\u00f7": "/",
    "\u2192": "->",
    "\u2190": "<-",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2260": "!=",
})

GUTENBERG_CLASSICS = [
    ("1342", "Pride and Prejudice"),
    ("84", "Frankenstein"),
    ("11", "Alice's Adventures in Wonderland"),
    ("1661", "The Adventures of Sherlock Holmes"),
    ("98", "A Tale of Two Cities"),
    ("174", "The Picture of Dorian Gray"),
    ("345", "Dracula"),
    ("74", "The Adventures of Tom Sawyer"),
    ("2701", "Moby-Dick"),
    ("1400", "Great Expectations"),
]

WIKI_PINNED_TITLES = [
    "Python (programming language)",
    "Computer science",
    "Machine learning",
    "Artificial intelligence",
    "Transformer (deep learning architecture)",
    "Mathematics",
    "Physics",
    "Astronomy",
    "Biology",
    "Chemistry",
    "World history",
    "Philosophy",
    "Algorithm",
    "Operating system",
    "Compiler",
    "Internet",
]


class CancelledError(RuntimeError):
    """Raised when the user cancels dataset generation."""


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Dataset build cancelled by user.")


def to_clean_ascii(text: str) -> str:
    """Translate smart punctuation to ASCII and strip remaining non-ASCII cleanly."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    text = text.translate(_ASCII_TRANS)
    out = "".join(c for c in text if c == "\n" or 32 <= ord(c) < 127)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _http_get_bytes(url: str, timeout: int = 30, headers: dict[str, str] | None = None) -> bytes:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_get_json(url: str, timeout: int = 30) -> Any:
    return json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None, timeout: int = 120) -> Any:
    hdrs = {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body[:400]}") from exc


def _split_and_cap(docs: list[str], target_chars: int, seed: int = 42) -> list[str]:
    """Deduplicate, split long docs, and sample deterministically up to target_chars."""
    cleaned = [d for d in (to_clean_ascii(x) for x in docs) if len(d) >= 40]
    cleaned = prepare_data.dedup_docs(prepare_data.split_long(cleaned, limit=25_000))
    rng = random.Random(seed)
    cleaned.sort()
    rng.shuffle(cleaned)
    out, total = [], 0
    for d in cleaned:
        if total >= target_chars and out:
            break
        if len(d) > target_chars and not out:
            d = d[:target_chars].strip()
        out.append(d)
        total += len(d)
    return out


# ------------------------------------------------------------------ 1. Curated Python code & docs
def _fetch_git_latest(cache: str, name: str, url: str, paths: list[str] | None) -> str:
    dst = os.path.join(cache, name)
    stamp = os.path.join(dst, ".mini-gpt-latest")
    # Refresh at most once per hour unless deleted
    if os.path.exists(stamp):
        try:
            ts = float(open(stamp, encoding="utf-8").read().strip())
            if time.time() - ts < 3600:
                return dst
        except Exception:
            pass
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst, exist_ok=True)
    git = lambda *a: subprocess.run(["git", "-C", dst, *a], check=True, capture_output=True, text=True)
    git("init", "-q")
    git("remote", "add", "origin", url)
    if paths:
        git("sparse-checkout", "set", "--no-cone", *paths)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", "HEAD")
    git("checkout", "-q", "FETCH_HEAD")
    with open(stamp, "w", encoding="utf-8") as f:
        f.write(str(time.time()))
    return dst


def _fetch_pypi_latest(cache: str, name: str, pinned_ver: str, pinned_url: str, pinned_sha: str) -> str:
    try:
        meta = _http_get_json(f"https://pypi.org/pypi/{urllib.parse.quote(name)}/json", timeout=20)
        ver = meta["info"]["version"]
        sdist = next((u for u in meta.get("urls", []) if u.get("packagetype") == "sdist"), None)
        if sdist:
            url = sdist["url"]
            sha = sdist.get("digests", {}).get("sha256", "")
            if sha:
                return prepare_data.fetch_pypi(cache, name, ver, url, sha)
    except Exception:
        pass
    return prepare_data.fetch_pypi(cache, name, pinned_ver, pinned_url, pinned_sha)


def collect_python_curated(
    target_chars: int,
    mode: str = "pinned",
    options: dict[str, Any] | None = None,
    progress_cb: ProgressCB | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[str], dict[str, Any]]:
    options = options or {}
    enabled_cats = set(options.get("categories") or prepare_data.TARGETS.keys())
    cache = os.path.join(CACHE_DIR, "sources_latest" if mode == "latest" else "sources")
    os.makedirs(cache, exist_ok=True)

    git_paths: dict[str, str] = {}
    lib_paths: dict[str, str] = {}
    total_steps = len(prepare_data.GIT_SOURCES) + len(prepare_data.PYPI_SOURCES)
    done = 0

    for name, (url, _ref, paths, _lic) in prepare_data.GIT_SOURCES.items():
        _check_cancel(cancel_event)
        if progress_cb:
            progress_cb(f"Fetching Python git source: {name} ({mode})...", int(done * 60 / max(1, total_steps)))
        if mode == "latest":
            git_paths[name] = _fetch_git_latest(cache, name, url, paths)
        else:
            git_paths[name] = prepare_data.fetch_git(cache, name)
        done += 1

    for name, ver, _lic, url, sha in prepare_data.PYPI_SOURCES:
        _check_cancel(cancel_event)
        if progress_cb:
            progress_cb(f"Fetching Python package: {name} ({mode})...", int(done * 60 / max(1, total_steps)))
        if mode == "latest":
            lib_paths[name] = _fetch_pypi_latest(cache, name, ver, url, sha)
        else:
            lib_paths[name] = prepare_data.fetch_pypi(cache, name, ver, url, sha)
        done += 1

    _check_cancel(cancel_event)
    if progress_cb:
        progress_cb("Cleaning and extracting Python code & docs...", 70)

    prepare_data.SEEN_PARAS.clear()
    pools: dict[str, list[str]] = {}
    if "prose: Python documentation" in enabled_cats:
        pools["prose: Python documentation"] = prepare_data.python_docs(os.path.join(git_paths["cpython"], "Doc"))
    if "prose: library documentation" in enabled_cats:
        pools["prose: library documentation"], _ = prepare_data.per_library(
            lib_paths, prepare_data.library_docs, prepare_data.PER_LIBRARY_DOCS
        )
    if "prose: PEPs" in enabled_cats:
        pools["prose: PEPs"] = prepare_data.pep_docs(os.path.join(git_paths["peps"], "peps"))
    if "code: standard library" in enabled_cats:
        pools["code: standard library"] = prepare_data.stdlib_code(os.path.join(git_paths["cpython"], "Lib"))
    if "code: TheAlgorithms" in enabled_cats:
        pools["code: TheAlgorithms"] = prepare_data.algos_code(git_paths["algos"])
    if "code: libraries" in enabled_cats:
        pools["code: libraries"], _ = prepare_data.per_library(
            lib_paths, prepare_data.library_code, prepare_data.PER_LIBRARY_CODE
        )

    total_budget = sum(prepare_data.TARGETS[k] for k in pools) or 1
    docs: list[str] = []
    section_stats: dict[str, dict[str, int]] = {}
    for k, pool in pools.items():
        _check_cancel(cancel_event)
        cat_target = max(10_000, int(target_chars * (prepare_data.TARGETS[k] / total_budget)))
        picked = prepare_data.take(prepare_data.split_long(prepare_data.dedup_docs(pool)), cat_target)
        section_stats[k] = {"docs": len(picked), "chars": sum(len(d) for d in picked)}
        docs.extend(picked)

    docs = _split_and_cap(docs, target_chars)
    return docs, {"mode": mode, "sections": section_stats, "docs": len(docs), "chars": sum(len(d) for d in docs)}


# ------------------------------------------------------------------ 2. General English prose, stories & Wikipedia
def _clean_gutenberg(raw: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I)
    if start_m:
        raw = raw[start_m.end():]
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", raw, re.I)
    if end_m:
        raw = raw[:end_m.start()]
    return to_clean_ascii(raw)


def _fetch_gutenberg_books(target_chars: int, progress_cb: ProgressCB | None, cancel_event: threading.Event | None) -> list[str]:
    cache = os.path.join(CACHE_DIR, "english", "gutenberg")
    os.makedirs(cache, exist_ok=True)
    docs, total = [], 0
    for idx, (gid, title) in enumerate(GUTENBERG_CLASSICS):
        _check_cancel(cancel_event)
        if total >= target_chars:
            break
        if progress_cb:
            progress_cb(f"Fetching Project Gutenberg book: {title}...", 10 + idx * 5)
        cached = os.path.join(cache, f"pg{gid}.txt")
        text = ""
        if os.path.exists(cached):
            with open(cached, encoding="utf-8", errors="replace") as f:
                text = f.read()
        else:
            for url in (
                f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
                f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
            ):
                try:
                    raw = _http_get_bytes(url, timeout=30).decode("utf-8", errors="replace")
                    text = _clean_gutenberg(raw)
                    if len(text) > 1000:
                        with open(cached, "w", encoding="utf-8") as f:
                            f.write(text)
                        break
                except Exception:
                    continue
        if text:
            chunks = prepare_data.split_long([text], limit=20_000)
            docs.extend(chunks)
            total += sum(len(c) for c in chunks)
    return docs


def _clean_wikipedia_extract(title: str, extract: str) -> str:
    lines = []
    for line in extract.splitlines():
        s = line.strip()
        if not s:
            lines.append("")
            continue
        m = re.match(r"^=+\s*(.*?)\s*=+$", s)
        if m:
            heading = m.group(1).strip()
            if heading.lower() in ("see also", "references", "external links", "further reading", "notes"):
                break
            lines.append(heading)
        else:
            lines.append(s)
    body = to_clean_ascii("\n".join(lines))
    if len(body) < 400:
        return ""
    return f"{to_clean_ascii(title)}\n\n{body}"


def _fetch_wikipedia_articles(
    target_chars: int,
    mode: str,
    topics: str,
    progress_cb: ProgressCB | None,
    cancel_event: threading.Event | None,
) -> list[str]:
    cache = os.path.join(CACHE_DIR, "english", "wikipedia")
    os.makedirs(cache, exist_ok=True)
    titles: list[str] = []
    topic_list = [t.strip() for t in (topics or "").split(",") if t.strip()]

    if topic_list:
        for t in topic_list:
            _check_cancel(cancel_event)
            try:
                q = urllib.parse.urlencode({
                    "action": "query", "list": "search", "srsearch": t, "srlimit": 5, "format": "json"
                })
                res = _http_get_json(f"https://en.wikipedia.org/w/api.php?{q}", timeout=20)
                for item in res.get("query", {}).get("search", []):
                    titles.append(item["title"])
            except Exception:
                titles.append(t)
    if mode == "pinned" or not titles:
        titles.extend(WIKI_PINNED_TITLES)

    docs, total = [], 0
    seen = set()
    for title in titles:
        _check_cancel(cancel_event)
        if total >= target_chars:
            break
        if title in seen:
            continue
        seen.add(title)
        slug = hashlib.sha1(title.encode("utf-8")).hexdigest()[:16]
        cached = os.path.join(cache, f"{slug}.txt")
        text = ""
        if mode == "pinned" and os.path.exists(cached):
            with open(cached, encoding="utf-8") as f:
                text = f.read()
        else:
            if progress_cb:
                progress_cb(f"Fetching Wikipedia: {title}...", 40)
            try:
                q = urllib.parse.urlencode({
                    "action": "query", "prop": "extracts", "explaintext": "1",
                    "titles": title, "redirects": "1", "format": "json",
                })
                res = _http_get_json(f"https://en.wikipedia.org/w/api.php?{q}", timeout=25)
                pages = res.get("query", {}).get("pages", {})
                for page in pages.values():
                    if "extract" in page:
                        text = _clean_wikipedia_extract(page.get("title", title), page["extract"])
                        if text:
                            with open(cached, "w", encoding="utf-8") as f:
                                f.write(text)
                        break
            except Exception:
                if os.path.exists(cached):
                    with open(cached, encoding="utf-8") as f:
                        text = f.read()
        if text:
            docs.append(text)
            total += len(text)

    if mode == "latest" and total < target_chars:
        for _ in range(4):
            _check_cancel(cancel_event)
            if total >= target_chars:
                break
            try:
                q = urllib.parse.urlencode({
                    "action": "query", "generator": "random", "grnnamespace": "0",
                    "grnlimit": "8", "prop": "extracts", "explaintext": "1", "format": "json",
                })
                res = _http_get_json(f"https://en.wikipedia.org/w/api.php?{q}", timeout=25)
                for page in res.get("query", {}).get("pages", {}).values():
                    text = _clean_wikipedia_extract(page.get("title", ""), page.get("extract", ""))
                    if text:
                        docs.append(text)
                        total += len(text)
            except Exception:
                break
    return docs


def _fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    target_chars: int,
    row_mapper: Callable[[dict[str, Any]], str],
    cache_subdir: str,
    mode: str,
    progress_cb: ProgressCB | None,
    cancel_event: threading.Event | None,
) -> list[str]:
    cache = os.path.join(CACHE_DIR, cache_subdir)
    os.makedirs(cache, exist_ok=True)
    docs, total = [], 0
    offset, page_size = 0, 100
    max_pages = 120
    for page in range(max_pages):
        _check_cancel(cancel_event)
        if total >= target_chars:
            break
        key = hashlib.sha1(f"{dataset}|{config}|{split}|{offset}".encode("utf-8")).hexdigest()[:16]
        cached = os.path.join(cache, f"{key}.json")
        rows_data = None
        if mode == "pinned" and os.path.exists(cached):
            with open(cached, encoding="utf-8") as f:
                rows_data = json.load(f)
        else:
            if progress_cb:
                pct = min(90, int((total / max(1, target_chars)) * 85) + 5)
                progress_cb(f"Fetching {dataset} rows ({offset}...)...", pct)
            url = (
                "https://datasets-server.huggingface.co/rows?"
                + urllib.parse.urlencode({
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "offset": offset,
                    "length": page_size,
                })
            )
            for attempt in range(3):
                try:
                    rows_data = _http_get_json(url, timeout=30)
                    with open(cached, "w", encoding="utf-8") as f:
                        json.dump(rows_data, f)
                    break
                except Exception:
                    if attempt == 2:
                        if os.path.exists(cached):
                            with open(cached, encoding="utf-8") as f:
                                rows_data = json.load(f)
                        else:
                            rows_data = None
                    else:
                        time.sleep(1.5 * (attempt + 1))
        if not rows_data:
            break
        rows = rows_data.get("rows", [])
        if not rows:
            break
        for item in rows:
            txt = to_clean_ascii(row_mapper(item.get("row", {})))
            if len(txt) >= 30:
                docs.append(txt)
                total += len(txt)
                if total >= target_chars:
                    break
        if len(rows) < page_size:
            break
        offset += page_size
    return docs


def collect_english_prose(
    target_chars: int,
    mode: str = "pinned",
    options: dict[str, Any] | None = None,
    progress_cb: ProgressCB | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[str], dict[str, Any]]:
    options = options or {}
    subtypes = options.get("subtypes") or ["gutenberg", "wikipedia", "tinystories"]
    wiki_topics = options.get("wiki_topics", "Python, science, space, history")
    per_sub = max(20_000, target_chars // max(1, len(subtypes)))
    docs: list[str] = []

    if "gutenberg" in subtypes:
        docs.extend(_fetch_gutenberg_books(per_sub, progress_cb, cancel_event))
    if "wikipedia" in subtypes:
        docs.extend(_fetch_wikipedia_articles(per_sub, mode, wiki_topics, progress_cb, cancel_event))
    if "tinystories" in subtypes:
        docs.extend(_fetch_hf_rows(
            "roneneldan/TinyStories", "default", "train", per_sub,
            lambda r: str(r.get("text", "")),
            os.path.join("english", "tinystories"),
            mode, progress_cb, cancel_event,
        ))

    docs = _split_and_cap(docs, target_chars)
    return docs, {"subtypes": subtypes, "docs": len(docs), "chars": sum(len(d) for d in docs)}


# ------------------------------------------------------------------ 3. Chat / Q&A pairs
def _format_chat_row(row: dict[str, Any]) -> str:
    if "messages" in row and isinstance(row["messages"], list):
        turns = []
        for m in row["messages"]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", m.get("from", "user"))).lower()
            content = str(m.get("content", m.get("value", ""))).strip()
            if not content:
                continue
            label = "Assistant" if role in ("assistant", "gpt", "model", "bot") else (
                "System" if role == "system" else "User"
            )
            turns.append(f"{label}: {content}")
        return "\n".join(turns)
    if "instruction" in row:
        inst = str(row.get("instruction", "")).strip()
        ctx = str(row.get("input", row.get("context", ""))).strip()
        ans = str(row.get("output", row.get("response", ""))).strip()
        if inst and ans:
            q = f"{inst}\n{ctx}" if ctx else inst
            return f"User: {q}\nAssistant: {ans}"
    for qk, ak in (("prompt", "completion"), ("question", "answer"), ("query", "response"), ("user", "assistant")):
        if qk in row and ak in row:
            q, a = str(row[qk]).strip(), str(row[ak]).strip()
            if q and a:
                return f"User: {q}\nAssistant: {a}"
    if "text" in row:
        return str(row["text"])
    return ""


def _read_chat_file(path: str) -> list[str]:
    docs: list[str] = []
    if not os.path.isfile(path):
        return docs
    ext = os.path.splitext(path)[1].lower()
    with open(path, encoding="utf-8", errors="replace") as f:
        raw = f.read()
    if ext == ".jsonl":
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    txt = _format_chat_row(obj)
                    if txt:
                        docs.append(txt)
            except Exception:
                continue
    elif ext == ".json":
        try:
            obj = json.loads(raw)
            items = obj if isinstance(obj, list) else obj.get("data", obj.get("conversations", [obj]))
            for item in items:
                if isinstance(item, dict):
                    txt = _format_chat_row(item)
                    if txt:
                        docs.append(txt)
        except Exception:
            pass
    else:
        for block in raw.split(SEP):
            if block.strip():
                docs.append(block.strip())
    return docs


def collect_chat_qa(
    target_chars: int,
    mode: str = "pinned",
    options: dict[str, Any] | None = None,
    progress_cb: ProgressCB | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[str], dict[str, Any]]:
    options = options or {}
    preset = options.get("preset", "alpaca")
    local_files = options.get("local_files") or []
    docs: list[str] = []

    for p in local_files:
        _check_cancel(cancel_event)
        docs.extend(_read_chat_file(p))

    hf_map = {
        "alpaca": ("tatsu-lab/alpaca", "default", "train"),
        "dolly": ("databricks/databricks-dolly-15k", "default", "train"),
        "no_robots": ("HuggingFaceH4/no_robots", "default", "train"),
    }
    if preset in hf_map:
        ds, cfg, spl = hf_map[preset]
        docs.extend(_fetch_hf_rows(
            ds, cfg, spl, target_chars,
            _format_chat_row,
            os.path.join("chat", preset),
            mode, progress_cb, cancel_event,
        ))

    docs = _split_and_cap(docs, target_chars)
    return docs, {"preset": preset, "docs": len(docs), "chars": sum(len(d) for d in docs)}


# ------------------------------------------------------------------ 4. Local files & folders
DEFAULT_LOCAL_EXTS = {".txt", ".md", ".rst", ".py", ".js", ".ts", ".json", ".jsonl", ".csv", ".yml", ".yaml"}
SKIP_LOCAL_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".pytest_cache"}


def _extract_local_file(path: str, clean_markup: bool = True) -> list[str]:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".json", ".jsonl"):
        chat_docs = _read_chat_file(path)
        if chat_docs:
            return chat_docs
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            raw = f.read()
    except Exception:
        return []
    if not raw.strip():
        return []
    if clean_markup:
        if ext == ".py":
            raw = prepare_data.clean_code(raw)
        elif ext == ".md":
            raw = prepare_data.clean_md(raw) or raw
        elif ext == ".rst":
            raw = prepare_data.clean_rst(raw) or raw
    cleaned = to_clean_ascii(raw)
    return [cleaned] if len(cleaned) >= 30 else []


def collect_local_files(
    target_chars: int,
    mode: str = "pinned",
    options: dict[str, Any] | None = None,
    progress_cb: ProgressCB | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[str], dict[str, Any]]:
    _ = mode
    options = options or {}
    paths = [p for p in (options.get("paths") or []) if p and os.path.exists(p)]
    clean_markup = bool(options.get("clean_markup", True))
    exts = set(options.get("extensions") or DEFAULT_LOCAL_EXTS)

    files: list[str] = []
    for p in paths:
        if os.path.isfile(p):
            files.append(p)
        elif os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs[:] = [d for d in sorted(dirs) if d not in SKIP_LOCAL_DIRS]
                for fn in sorted(names):
                    if os.path.splitext(fn)[1].lower() in exts:
                        files.append(os.path.join(root, fn))

    docs: list[str] = []
    for i, fp in enumerate(files):
        _check_cancel(cancel_event)
        if progress_cb and (i % 10 == 0 or i == len(files) - 1):
            progress_cb(f"Reading local file {i + 1}/{len(files)}: {os.path.basename(fp)}",
                        int((i + 1) * 90 / max(1, len(files))))
        docs.extend(_extract_local_file(fp, clean_markup=clean_markup))

    docs = _split_and_cap(docs, target_chars)
    return docs, {"files": len(files), "docs": len(docs), "chars": sum(len(d) for d in docs)}


# ------------------------------------------------------------------ 5. Hugging Face & GitHub URLs
def _discover_hf_meta(dataset: str, config: str = "", split: str = "") -> tuple[str, str, str]:
    splits_url = f"https://datasets-server.huggingface.co/splits?dataset={urllib.parse.quote(dataset)}"
    info = _http_get_json(splits_url, timeout=20)
    avail = info.get("splits", [])
    if not avail:
        raise RuntimeError(f"No readable splits found for Hugging Face dataset '{dataset}'.")
    chosen = avail[0]
    for s in avail:
        if (not config or s.get("config") == config) and (not split or s.get("split") == split):
            chosen = s
            break
    cfg = config or chosen["config"]
    spl = split or chosen["split"]

    first_url = "https://datasets-server.huggingface.co/first-rows?" + urllib.parse.urlencode({
        "dataset": dataset, "config": cfg, "split": spl
    })
    first = _http_get_json(first_url, timeout=20)
    rows = first.get("rows", [])
    col = ""
    if rows:
        row = rows[0].get("row", {})
        for preferred in ("text", "content", "code", "body", "story", "article", "messages", "instruction"):
            if preferred in row:
                col = preferred
                break
        if not col:
            for k, v in row.items():
                if isinstance(v, str) and len(v) > 20:
                    col = k
                    break
            if not col and row:
                col = next(iter(row.keys()))
    return cfg, spl, col


def _extract_github_repo(url: str, target_chars: int, mode: str, exts: set[str],
                         progress_cb: ProgressCB | None, cancel_event: threading.Event | None) -> list[str]:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", url.strip().rstrip("/"))[-64:]
    dst = os.path.join(CACHE_DIR, "github", slug)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isdir(os.path.join(dst, ".git")):
        if mode == "latest":
            if progress_cb:
                progress_cb(f"Pulling latest GitHub repo: {url}...", 20)
            subprocess.run(["git", "-C", dst, "pull", "--ff-only"], capture_output=True, text=True, timeout=60)
    else:
        if progress_cb:
            progress_cb(f"Cloning GitHub repo: {url}...", 15)
        res = subprocess.run(["git", "clone", "--depth", "1", url, dst], capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            raise RuntimeError(f"git clone failed for {url}: {(res.stderr or res.stdout).strip()}")

    docs: list[str] = []
    total = 0
    for root, dirs, names in os.walk(dst):
        _check_cancel(cancel_event)
        dirs[:] = [d for d in sorted(dirs) if d not in SKIP_LOCAL_DIRS]
        for fn in sorted(names):
            if os.path.splitext(fn)[1].lower() in exts:
                extracted = _extract_local_file(os.path.join(root, fn), clean_markup=True)
                docs.extend(extracted)
                total += sum(len(d) for d in extracted)
                if total >= target_chars * 2:
                    return docs
    return docs


def collect_hf_and_github(
    target_chars: int,
    mode: str = "pinned",
    options: dict[str, Any] | None = None,
    progress_cb: ProgressCB | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[str], dict[str, Any]]:
    options = options or {}
    hf_dataset = (options.get("hf_dataset") or "").strip()
    hf_config = (options.get("hf_config") or "").strip()
    hf_split = (options.get("hf_split") or "").strip()
    hf_column = (options.get("hf_column") or "").strip()
    github_urls = [u.strip() for u in (options.get("github_urls") or []) if u and u.strip()]
    raw_exts = options.get("github_exts", ".py,.md,.txt,.rst")
    exts = {e.strip().lower() if e.strip().startswith(".") else "." + e.strip().lower()
            for e in raw_exts.split(",") if e.strip()} or {".py", ".md", ".txt"}

    docs: list[str] = []
    parts = (1 if hf_dataset else 0) + len(github_urls)
    per_target = max(20_000, target_chars // max(1, parts))

    if hf_dataset:
        _check_cancel(cancel_event)
        if progress_cb:
            progress_cb(f"Inspecting Hugging Face dataset {hf_dataset}...", 10)
        cfg, spl, auto_col = _discover_hf_meta(hf_dataset, hf_config, hf_split)
        col = hf_column or auto_col

        def _map_row(row: dict[str, Any]) -> str:
            if col == "messages" or "messages" in row or "instruction" in row:
                formatted = _format_chat_row(row)
                if formatted:
                    return formatted
            val = row.get(col, "")
            return val if isinstance(val, str) else json.dumps(val)

        docs.extend(_fetch_hf_rows(
            hf_dataset, cfg, spl, per_target, _map_row,
            os.path.join("hf", re.sub(r"[^A-Za-z0-9_.-]+", "_", hf_dataset)),
            mode, progress_cb, cancel_event,
        ))

    for gurl in github_urls:
        _check_cancel(cancel_event)
        docs.extend(_extract_github_repo(gurl, per_target, mode, exts, progress_cb, cancel_event))

    docs = _split_and_cap(docs, target_chars)
    return docs, {"hf_dataset": hf_dataset, "github_urls": github_urls, "docs": len(docs), "chars": sum(len(d) for d in docs)}


# ------------------------------------------------------------------ 6. AI-generated synthetic data
def list_ollama_models(base_url: str = "http://localhost:11434") -> list[str]:
    url = base_url.rstrip("/") + "/api/tags"
    data = _http_get_json(url, timeout=5)
    return [m["name"] for m in data.get("models", []) if "name" in m]


def _call_llm(provider: str, cfg: dict[str, Any], system_prompt: str, user_prompt: str) -> str:
    if provider == "ollama":
        base = (cfg.get("ollama_url") or "http://localhost:11434").rstrip("/")
        model = cfg.get("ollama_model") or ""
        if not model:
            models = list_ollama_models(base)
            if not models:
                raise RuntimeError("No local Ollama models found. Run `ollama pull llama3.2` first.")
            model = models[0]
        res = _http_post_json(
            f"{base}/api/chat",
            {
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "options": {"temperature": 0.85},
            },
            timeout=180,
        )
        return res.get("message", {}).get("content", "")

    if provider == "gemini":
        key = (cfg.get("gemini_api_key") or "").strip()
        model = (cfg.get("gemini_model") or "gemini-2.5-flash").strip()
        if not key:
            raise RuntimeError("Gemini API key is empty. Set it in Settings.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(key)}"
        )
        res = _http_post_json(
            url,
            {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.85},
            },
            timeout=120,
        )
        cands = res.get("candidates", [])
        if not cands:
            raise RuntimeError(f"Gemini returned no candidates: {res}")
        parts = cands[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)

    if provider == "openai":
        base = (cfg.get("openai_base_url") or "https://api.openai.com/v1").rstrip("/")
        key = (cfg.get("openai_api_key") or "").strip()
        model = (cfg.get("openai_model") or "gpt-4o-mini").strip()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        res = _http_post_json(
            f"{base}/chat/completions",
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.85,
            },
            headers=headers,
            timeout=120,
        )
        choices = res.get("choices", [])
        if not choices:
            raise RuntimeError(f"OpenAI-compatible endpoint returned no choices: {res}")
        return choices[0].get("message", {}).get("content", "")

    raise RuntimeError(f"Unknown synthetic provider: {provider}")


def test_llm_connection(provider: str, cfg: dict[str, Any]) -> tuple[bool, str]:
    try:
        reply = _call_llm(
            provider, cfg,
            "You are a connection test. Reply briefly.",
            "Reply with the single word: READY",
        )
        return True, f"Connected! Model replied: {reply.strip()[:80]}"
    except Exception as exc:
        return False, str(exc)


def collect_synthetic_llm(
    target_chars: int,
    mode: str = "latest",
    options: dict[str, Any] | None = None,
    progress_cb: ProgressCB | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[str], dict[str, Any]]:
    _ = mode
    options = options or {}
    provider = options.get("provider", "ollama")
    topic = (options.get("topic") or "Python programming and problem solving").strip()
    style = options.get("style", "Chat / Q&A")
    num_examples = int(options.get("num_examples", 40))
    batch_size = max(1, min(10, int(options.get("batch_size", 4))))
    llm_cfg = options.get("llm_config") or {}

    style_instructions = {
        "Chat / Q&A": (
            "Generate realistic User/Assistant conversations formatted strictly as:\n"
            "User: <question or task>\nAssistant: <clear, helpful answer>"
        ),
        "Python Code + Docstrings": (
            "Generate clean, self-contained Python functions or small classes with informative docstrings "
            "and type hints, no markdown fences."
        ),
        "Short Stories / Prose": (
            "Generate engaging, well-written short stories or narrative paragraphs in plain English ASCII text."
        ),
        "Factual Articles": (
            "Generate concise, informative encyclopedia-style articles with a title and 2-4 clear paragraphs."
        ),
    }
    guide = style_instructions.get(style, style_instructions["Chat / Q&A"])
    system_prompt = (
        "You are a training data generator for a small language model (miniGPT). "
        "Output ONLY clean ASCII plain text training examples separated by the exact marker ===DOC===. "
        "Do not add numbering, preamble, or commentary outside the examples."
    )

    docs: list[str] = []
    total_chars = 0
    rounds = max(1, (num_examples + batch_size - 1) // batch_size)
    for r in range(rounds):
        _check_cancel(cancel_event)
        if total_chars >= target_chars or len(docs) >= num_examples:
            break
        pct = min(95, int((r / max(1, rounds)) * 90) + 5)
        if progress_cb:
            progress_cb(f"Generating synthetic data ({provider}, batch {r + 1}/{rounds})...", pct)
        user_prompt = (
            f"Topic: {topic}\n"
            f"Format: {guide}\n"
            f"Generate {batch_size} diverse, non-repetitive examples (batch #{r + 1}, vary angles and difficulty). "
            f"Separate each example with ===DOC=== on its own line."
        )
        raw = _call_llm(provider, llm_cfg, system_prompt, user_prompt)
        parts = [to_clean_ascii(p) for p in raw.split("===DOC===")]
        for p in parts:
            if len(p) >= 40:
                docs.append(p)
                total_chars += len(p)

    docs = _split_and_cap(docs, target_chars)
    return docs, {"provider": provider, "topic": topic, "style": style, "docs": len(docs), "chars": sum(len(d) for d in docs)}


# ------------------------------------------------------------------ Dataset orchestration & management
SOURCE_REGISTRY = {
    "python_curated": collect_python_curated,
    "english_prose": collect_english_prose,
    "chat_qa": collect_chat_qa,
    "local_files": collect_local_files,
    "hf_github": collect_hf_and_github,
    "synthetic_llm": collect_synthetic_llm,
}


def build_dataset(
    name: str,
    recipe: dict[str, Any],
    progress_cb: ProgressCB | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run enabled source collectors and write datasets/<name>/{train.txt,val.txt,manifest.json,recipe.json}."""
    safe = sanitize_name(name, "custom_dataset")
    out_dir = os.path.join(DATASETS_DIR, safe)
    os.makedirs(out_dir, exist_ok=True)

    target_mb = max(0.05, float(recipe.get("target_mb", 6.0)))
    total_target_chars = int(target_mb * 1_000_000)
    mode = recipe.get("mode", "pinned")
    sources = recipe.get("sources", {})

    enabled = [
        (k, cfg)
        for k, cfg in sources.items()
        if k in SOURCE_REGISTRY and cfg.get("enabled")
    ]
    if not enabled:
        raise ValueError("Enable at least one data source before building a dataset.")

    total_weight = sum(max(0.1, float(cfg.get("weight", 1.0))) for _, cfg in enabled)
    all_docs: list[str] = []
    source_reports: dict[str, Any] = {}

    for idx, (key, cfg) in enumerate(enabled):
        _check_cancel(cancel_event)
        weight = max(0.1, float(cfg.get("weight", 1.0)))
        budget = max(20_000, int(total_target_chars * (weight / total_weight)))
        if progress_cb:
            progress_cb(f"Collecting source [{idx + 1}/{len(enabled)}]: {key}...", int(idx * 85 / len(enabled)))

        def _sub_cb(msg: str, sub_pct: int, _idx: int = idx) -> None:
            if progress_cb:
                overall = int(((_idx + sub_pct / 100.0) / len(enabled)) * 85)
                progress_cb(msg, overall)

        collector = SOURCE_REGISTRY[key]
        docs, meta = collector(
            target_chars=budget,
            mode=mode,
            options=cfg.get("options") or {},
            progress_cb=_sub_cb,
            cancel_event=cancel_event,
        )
        source_reports[key] = meta
        all_docs.extend(docs)

    _check_cancel(cancel_event)
    if progress_cb:
        progress_cb("Deduplicating and splitting train/val...", 90)

    all_docs = prepare_data.dedup_docs([to_clean_ascii(d) for d in all_docs if len(d.strip()) >= 30])
    if not all_docs:
        raise RuntimeError("No usable text documents were collected from the selected sources.")

    # Ensure at least 2 documents so val.txt is never empty
    if len(all_docs) == 1:
        text = all_docs[0]
        split_at = max(1, int(len(text) * 0.9))
        all_docs = [text[:split_at].strip(), text[split_at:].strip()]

    rng = random.Random(42)
    all_docs.sort()
    rng.shuffle(all_docs)

    total_chars = sum(len(d) for d in all_docs)
    n_val = max(1, int(len(all_docs) * 0.02))
    # Guarantee enough validation text when dataset is medium/small
    val = all_docs[:n_val]
    train = all_docs[n_val:]
    while len(train) > 4 and sum(len(d) for d in val) < min(4096, total_chars // 10):
        val.append(train.pop())

    train_str = SEP.join(train) + "\n"
    val_str = SEP.join(val) + "\n"

    with open(os.path.join(out_dir, "train.txt"), "w", encoding="utf-8") as f:
        f.write(train_str)
    with open(os.path.join(out_dir, "val.txt"), "w", encoding="utf-8") as f:
        f.write(val_str)

    digests = {}
    for fn in ("train.txt", "val.txt"):
        with open(os.path.join(out_dir, fn), "rb") as f:
            digests[fn] = hashlib.sha256(f.read()).hexdigest()
    pure_pinned_python = (
        mode == "pinned"
        and len(enabled) == 1
        and enabled[0][0] == "python_curated"
        and abs(target_mb - 36.0) < 2.0
    )
    manifest = {
        "name": safe,
        "mode": mode,
        "target_mb": target_mb,
        "pure_pinned_python": pure_pinned_python,
        "train_docs": len(train),
        "val_docs": len(val),
        "train_chars": len(train_str),
        "val_chars": len(val_str),
        "sources": source_reports,
        "sha256": digests,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(out_dir, "recipe.json"), "w", encoding="utf-8") as f:
        json.dump(recipe, f, indent=2)

    if progress_cb:
        progress_cb(f"Dataset '{safe}' ready ({len(train_str) / 1e6:.2f} MB train, {len(val_str) / 1e3:.1f} KB val).", 100)
    return {"path": out_dir, **manifest}


def list_datasets() -> list[dict[str, Any]]:
    """List built datasets in datasets/*/ plus legacy data/ if built."""
    items: list[dict[str, Any]] = []
    if os.path.isdir(DATASETS_DIR):
        for name in sorted(os.listdir(DATASETS_DIR)):
            d = os.path.join(DATASETS_DIR, name)
            tr = os.path.join(d, "train.txt")
            va = os.path.join(d, "val.txt")
            if os.path.isdir(d) and os.path.isfile(tr) and os.path.isfile(va):
                items.append(_inspect_dataset_dir(name, d, is_legacy=False))

    legacy = os.path.join(REPO_DIR, "data")
    if os.path.isfile(os.path.join(legacy, "train.txt")) and os.path.isfile(os.path.join(legacy, "val.txt")):
        items.append(_inspect_dataset_dir("data (default)", legacy, is_legacy=True))
    return items


def _inspect_dataset_dir(name: str, path: str, is_legacy: bool) -> dict[str, Any]:
    tr_size = os.path.getsize(os.path.join(path, "train.txt"))
    va_size = os.path.getsize(os.path.join(path, "val.txt"))
    manifest: dict[str, Any] = {}
    mf = os.path.join(path, "manifest.json")
    if os.path.isfile(mf):
        try:
            with open(mf, encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}
    return {
        "id": "data" if is_legacy else name,
        "label": name,
        "path": path,
        "is_legacy": is_legacy,
        "train_chars": manifest.get("train_chars", tr_size),
        "val_chars": manifest.get("val_chars", va_size),
        "train_docs": manifest.get("train_docs", 0),
        "val_docs": manifest.get("val_docs", 0),
        "mode": manifest.get("mode", "pinned" if is_legacy else "custom"),
        "pure_pinned_python": bool(manifest.get("pure_pinned_python", is_legacy)),
        "sources": manifest.get("sources", {}),
        "created_at": manifest.get("created_at", ""),
    }


def delete_dataset(name: str) -> bool:
    target = os.path.join(DATASETS_DIR, sanitize_name(name, name))
    if os.path.isdir(target):
        shutil.rmtree(target)
        return True
    return False


def read_dataset_preview(path: str, max_chars: int = 4000) -> str:
    tr = os.path.join(path, "train.txt")
    if not os.path.isfile(tr):
        return ""
    with open(tr, encoding="utf-8", errors="replace") as f:
        return f.read(max_chars)
