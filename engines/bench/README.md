# Engine benchmark

A fixed test battery for the servers in `../`. Use it for every new engine, model or setting, so
that the results stay comparable with `../BENCHMARKS.md`.

## Run it

```sh
ENGINE=<engine>-<model> engines/bench/run.sh      # for example ENGINE=strata-swift
```

`run.sh` does these steps:

1. Starts `just serve-<engine>-<model>` (which runs the setup recipe first, when it has one).
2. Waits until `GET http://127.0.0.1:8100/health` answers 200, and prints how long that took and
   the VRAM in use.
3. Runs `bench.py` against the server.
4. Stops the container `clanker-<engine>-<model>`.
5. Prints the medians (`report.py`) and the amdgpu kernel messages since the start, without the
   boot lines.

Only one server can run at a time: stop any other server first. `LABEL=<name>` gives the results
another label than the engine name, for example for a run with other settings.

## What it measures

`bench.py` sends four prompts to `/v1/chat/completions`, three times each, after one short warm-up
request. Every answer is limited to 1,024 tokens and streamed.

| Prompt | Content | Length (Qwen3.8 tokenizer) |
|---|---|---|
| `big` | A generated Python module (104,000 characters, a fixed seed) and a request to review it | 36.2K tokens (41.9K with the Inkling tokenizer) |
| `write-fn` | Write an interval-merge function with tests | about 120 tokens |
| `explain` | Explain a B-tree index | about 120 tokens |
| `refactor` | Refactor a short Rust function | about 190 tokens |

A random 64-bit number opens every prompt, so that no run reuses a cached prefix.

For every request it records:

- `ttft_s`: the time to the first streamed token (reasoning or content).
- `prefill_tps` = prompt tokens / `ttft_s`.
- `decode_tps` = (completion tokens - 1) / (time of the last token - time of the first token).
- the token counts from the `usage` block, and the server's own `timings` block when it sends one.

`report.py` prints the median of the three runs per prompt, and the lowest and highest decode speed.
In `../BENCHMARKS.md`, "prefill" is the `big` prompt, "decode, long prompt" is the `big` prompt and
"decode, short prompts" is the range over the three short prompts.

## Requirements for a new server

- A `serve-<engine>-<model>` recipe in the justfile, and a container named
  `clanker-<engine>-<model>`.
- The server listens on `127.0.0.1:8100` and has `GET /health`.
- An OpenAI-compatible `/v1/models` and `/v1/chat/completions` with streaming and
  `stream_options.include_usage`.
- A context of at least 48K tokens, so that the `big` prompt fits. Use 131,072 to compare with the
  other rows of `../BENCHMARKS.md`.
- `bench.py` sends `Authorization: Bearer <CLANKER_API_KEY>`. A server without a key must ignore it.

## Results

`run.sh` writes `~/.local/state/clanker-bench/<time>-<label>.jsonl`, one line per request, and the
server's output to `<label>.log` in the same folder. To compare runs:

```sh
python3 -I engines/bench/report.py ~/.local/state/clanker-bench/*-<label-a>.jsonl ~/.local/state/clanker-bench/*-<label-b>.jsonl
```

Add the result to `../BENCHMARKS.md`: a row in the summary table with the engine, model, quant,
prefill, decode, context and the recipe, and the quality numbers of the quant if its publisher
gives them.

## Limits

- Speed only. It does not check that the answers are correct.
- The answers are sampled with each server's own settings, so a drafter's acceptance rate, and with
  it the decode speed, changes with the text. Compare medians, and look at the spread.
- The token counts depend on the model's tokenizer, so the `big` prompt has another length for
  another model family. Prefill in tokens per second stays comparable.
- The first start after a download is slower (downloads, packs, caches); a run measures the server
  only after `/health` answers.
- The results depend on the free VRAM, so they change when the display moves to another GPU.
