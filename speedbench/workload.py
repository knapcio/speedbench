"""Frozen balanced-v1 workload. No selection by observed speed."""
import hashlib
import json
from pathlib import Path

from . import agent

VERSION = "speedbench-balanced-v1"
SHORT = ("prose", "code", "structured", "multilingual")
TOOLS = ("agentic-01", "agentic-06")
DATA = Path(__file__).resolve().parent.parent / "prompts"

# Complete the short categories to 16 independent tasks each.
EXTRA = {
    "code": [
        "Build a small CSV reader in Swift that handles escaped quotes and missing fields. Include example tests.",
        "In Lua, implement a priority queue with stable tie breaking and show how to schedule four jobs.",
    ],
    "structured": [
        "Design a JSON event stream for a parcel travelling across three countries. Include ten scans with local times.",
        "Create an INI file for a wildlife camera with separate day, night, storage and telemetry profiles.",
        "Return a Markdown table of twelve museum exhibits with materials, period, origin and a short label.",
        "Give a sample GeoJSON collection of ten fictional parks, each with a point, area and opening hours.",
    ],
    "multilingual": [
        "Beschreibe ausführlich, wie aus einem alten Bahnhof ein Kulturzentrum für das ganze Viertel wird.",
        "Cuenta la historia de una violinista que se pierde durante un festival y conoce a una familia de músicos.",
        "Explique en plusieurs paragraphes comment organiser une bibliothèque de quartier avec des bénévoles.",
        "Racconta in dettaglio una giornata di lavoro di un restauratore di mosaici in una città di mare.",
        "Escreva um guia detalhado para escolher plantas para uma varanda pequena e ensolarada.",
        "Поясни на прикладах, як птахи орієнтуються під час далеких перельотів і як це вивчають науковці.",
        "请详细解释一座城市如何利用雨水花园改善排水，并举出几个具体的设计案例。",
        "初めて長距離の自転車旅行に出る人に向けて、準備から旅先での工夫まで詳しく説明してください。",
    ],
}


def build(body):
    """First three eligible prompts per category, in the original file order.
    Every eight consecutive jobs in the pool contain two per short category.
    """
    counts, decode = {}, []
    groups = {c: [] for c in SHORT}
    by_id = {p["id"]: p for p in body["prompts"]}
    for p in body["prompts"]:
        if p.get("tools"):
            continue
        category = p["category"]
        if counts.get(category, 0) < 3:
            decode.append(p)
            counts[category] = counts.get(category, 0) + 1
        if category in groups:
            groups[category].append(p)
    for category, texts in EXTRA.items():
        groups[category].extend({"id": "wave-%s-%02d" % (category, i + 1), "category": category,
                                 "messages": [{"role": "user", "content": text}]} for i, text in enumerate(texts))
    # Rotate categories within each group of four.
    pool = [groups[SHORT[(j + i) % 4]][i] for i in range(16) for j in range(4)]
    return {"version": VERSION, "prompts": decode, "pool": pool, "tools": [by_id[k] for k in TOOLS]}


def load(body, mode="balanced", skip_tools=False):
    if mode == "release-gate":
        from . import release
        data = release.build(skip_tools)
    else:
        data = build(body)
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return data, hashlib.sha256(raw).hexdigest()


def sources():
    """Only bundled, frozen benchmark fixtures are sent. Never read a user's code."""
    prose = (DATA / "balanced-prose-v1.txt").read_text(encoding="utf-8")
    code = (DATA / "balanced-code-v1.txt").read_text(encoding="utf-8")
    body, _ = agent.load()
    conversations = []
    for c in body["conversations"]:
        # Omit the same long system prompt repeated at the start of every conversation.
        for m in agent.request_messages(body, c, len(c["turns"]) + 1)[1:]:
            text = m.get("content") or ""
            if m.get("tool_calls"):
                text += " " + json.dumps(m["tool_calls"], sort_keys=True)
            conversations.append(m["role"] + "> " + text)
    chat = "\n".join(conversations)
    parts = []
    for offset in range(0, max(map(len, (code, prose, chat))), 2048):
        for label, src in (("Code", code), ("Documentation", prose), ("Transcript", chat)):
            section = src[offset:offset+2048]
            if section:
                parts.append("### %s\n%s" % (label, section))
    return {"prose": prose, "mixed": "\n\n".join(parts)}


def document(source, n_chars, salt):
    prefix = salt + "\n\n"
    # Truncate instead of repeating. The caller checks whether the corpus was exhausted.
    return prefix + source[:max(0, n_chars - len(prefix))]
