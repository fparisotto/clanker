"""Prefill and decode speed of an OpenAI-compatible server, in the row format of clanker-bench.

Each row: label, model, prompt, run, prompt_tokens, completion_tokens, ttft_s, prefill_tps, decode_tps.
prefill_tps = prompt_tokens / ttft_s; decode_tps = (completion_tokens - 1) / (end - first token).
A random nonce opens every prompt, so no run reuses a cached prefix.
"""

import argparse
import json
import random
import time
import urllib.request

SHORT = {
    "write-fn": "Write a Python function that merges overlapping intervals in a list of (start, end) pairs. "
    "Give the full implementation with type hints, a docstring, edge cases, and five unit tests with pytest. "
    "Explain the complexity at the end.",
    "explain": "Explain how a B-tree index works in a relational database: node layout, search, insertion "
    "with splits, deletion with merges, and why it suits disks better than a binary search tree. "
    "Use a worked example with concrete keys.",
    "refactor": "Refactor this Rust function to return Result instead of panicking, remove the clones, and "
    "split it into small functions. Show the final code and explain each change.\n\n"
    "fn load(path: String) -> Vec<String> {\n    let text = std::fs::read_to_string(path.clone()).unwrap();\n"
    "    let mut out = Vec::new();\n    for line in text.lines() {\n        let l = line.to_string().clone();\n"
    "        if l.trim().len() > 0 { out.push(l.trim().to_string()); }\n    }\n    out\n}",
}


def big_prompt(target_chars: int) -> str:
    rng = random.Random(7)
    parts = []
    i = 0
    while sum(map(len, parts)) < target_chars:
        a, b = rng.randint(1, 999), rng.randint(1, 999)
        parts.append(
            f"def handler_{i}(request, store):\n"
            f"    \"\"\"Handle route /api/v1/item/{i}: validate, load and update the record.\"\"\"\n"
            f"    key = request.get('id', {a})\n"
            f"    value = store.load(key) or {{'count': {b}, 'tags': ['t{i % 17}', 'x{i % 5}']}}\n"
            f"    if value['count'] > {a + b}:\n"
            f"        raise ValueError('limit {i} exceeded for %s' % key)\n"
            f"    value['count'] += {i % 9 + 1}\n"
            f"    store.save(key, value)\n"
            f"    return {{'status': 'ok', 'id': key, 'count': value['count']}}\n\n"
        )
        i += 1
    return (
        "".join(parts)
        + "\nReview the module above. List the handlers that share a bug pattern, then write a refactored, "
        "generic version of the handler with tests."
    )


def run_one(url, key, model, text, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": f"[{random.getrandbits(64):016x}]\n{text}"}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), headers)
    start = time.perf_counter()
    first = end = None
    usage = timings = None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    end = now
            usage = chunk.get("usage") or usage
            timings = chunk.get("timings") or timings
    ttft = first - start
    completion = usage["completion_tokens"]
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": completion,
        "ttft_s": round(ttft, 3),
        "prefill_tps": round(usage["prompt_tokens"] / ttft, 1),
        "decode_tps": round((completion - 1) / (end - first), 1),
        "server_timings": timings,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--key-file")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--big-chars", type=int, default=104000)
    p.add_argument("--prompts", default="big,write-fn,explain,refactor")
    a = p.parse_args()
    key = open(a.key_file).read().strip() if a.key_file else None
    req = urllib.request.Request(f"{a.url}/v1/models", headers={"Authorization": f"Bearer {key}"} if key else {})
    model = json.load(urllib.request.urlopen(req))["data"][0]["id"]
    prompts = dict(SHORT, big=big_prompt(a.big_chars))
    # Warm-up: the first request after a start pays one-time library loads.
    run_one(a.url, key, model, SHORT["explain"], 32)
    with open(a.out, "a") as out:
        for name in a.prompts.split(","):
            for run in range(a.runs):
                row = {"label": a.label, "model": model, "prompt": name, "run": run}
                row.update(run_one(a.url, key, model, prompts[name], a.max_tokens))
                print(json.dumps(row), flush=True)
                out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
