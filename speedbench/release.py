"""Fixed release workload. Tool results are fixtures and calls are never executed."""
import json

LOOKUP = {"type": "function", "function": {
    "name": "lookup_stock", "description": "Return stock counts by warehouse for one item.",
    "parameters": {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]}}}


def build(skip_tools=False):
    prompts, tools, pool = [], [], []
    for item in ("compass", "lantern"):
        task = ("Return only a JSON object with item '%s' and a shipments array of eight entries. "
                "Each entry must have a unique integer id, a destination city, a positive quantity, "
                "a shipping date and a tracking object with carrier and status. Use realistic examples." % item)
        for thinking in (False, True):
            prompts.append({"id": "structured-%s-%s" % (item, "on" if thinking else "off"),
                            "category": "structured", "thinking": thinking, "max_tokens": 640,
                            "messages": [{"role": "user", "content": task}]})
        if skip_tools:
            continue
        history = [{"role": "user", "content": "I need 60 units of the %s." % item},
                   {"role": "assistant", "content": "Should I check warehouse inventory?"},
                   {"role": "user", "content": "Yes. Call lookup_stock for the %s now." % item}]
        call = {"id": "call_1", "type": "function", "function": {
            "name": "lookup_stock", "arguments": json.dumps({"item": item})}}
        answer = history + [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"north":38,"south":31,"west":12}'},
            {"role": "user", "content": "Use that result. Return only concise JSON with item, requested, "
                                        "available, and allocations (an array of warehouse and quantity pairs)."}]
        for group, kind, messages in ((tools, "tool-call", history), (prompts, "agentic", answer)):
            group.append({"id": kind + "-" + item, "category": kind, "messages": messages,
                          "tools": [LOOKUP], "thinking": False, "max_tokens": 320})

    for i in range(64):
        payload = "\n".join("Batch %02d / parcel %02d / aisle %02d / ready" % (i, j, (i + j) % 17)
                            for j in range(1, 13))
        task = ("Check silently whether the parcel numbers are consecutive. If so, copy the following "
                "records verbatim as your entire final answer, without fences or commentary.\n\n" + payload)
        pool.append({"id": "think-copy-%02d" % i, "category": "think-copy", "thinking": True,
                     "max_tokens": 1024, "expected": payload, "messages": [{"role": "user", "content": task}]})
    return {"version": "speedbench-release-gate-v1", "prompts": prompts + pool[:8], "pool": pool, "tools": tools}


def check_answer(r, prompt):
    """Retain completion diagnostics even when text and chunk traces are discarded."""
    if not r.get("ok"):
        return
    content = r["text"]["content"].strip()
    if prompt["category"] == "think-copy":
        r["transition"] = bool(r["reasoning_chars"] and content)
        r["copy_match"] = content == prompt["expected"]
    else:
        try:
            r["json_object"] = isinstance(json.loads(content), dict)
        except (ValueError, RecursionError):
            r["json_object"] = False
