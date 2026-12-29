# Engine benchmarks

Measured on 2026-11-24, 2026-11-25, 2026-11-29, 2026-12-03, 2026-12-04, 2026-12-06, 2026-12-12, 2026-12-15,
2026-12-19, 2026-12-20, 2026-12-22, 2026-12-27 and 2026-12-29: RX 9070 XT 16 GB (gfx1201), Ryzen 9 9950X, 64 GB RAM, with the display on the RX 9070 XT. Each row names its engine version. The radiance
rows with a recipe use the version that the compose file pins, 2.13.0, and the Strata rows with a recipe 0.2.44.
The llama.cpp recipe pins build 13728; its row was measured on build 13326. The raw results are in `~/.local/state/clanker-bench/*.jsonl`. No amdgpu reset or fault
in the kernel log during any run. When a container stops, amdgpu logs some `Freeing queue vital
buffer ..., queue evicted` lines: they come from the release of the GPU queues.

## Summary of the engines (display on the dGPU)

RX 9070 XT 16 GB, Ryzen 9 9950X, 64 GB RAM. Prefill on the long prompt; decode as the median of
1,024-token answers. Context: the tokens that the server holds for one request. The sections below
have the method and the details.

| Engine | Model | Quant (size) | Prefill, long prompt | Decode, long prompt | Decode, short prompts | Context | Notes |
|---|---|---|---|---|---|---|---|
| Strata 0.2.44, ROCm | Swift 1.5 (Qwen3.8-Flash-Next fine-tune, MoE) | IQ3_XXS (76 GB) | 4,051 tok/s | 83 tok/s | 82 to 103 tok/s | 131K | `serve-strata-swift`; experts in RAM, 15 CPU workers; MTP drafter; 1 GiB of VRAM kept free |
| Strata 0.2.34, ROCm | Swift 1.5 (Qwen3.8-Flash-Next fine-tune, MoE) | IQ3_XXS (76 GB) | 3,320 tok/s | 81 tok/s | 87 to 97 tok/s | 131K | the same recipe on 0.2.34; experts in RAM, 15 CPU workers; MTP drafter; 1 GiB of VRAM kept free |
| Strata 0.2.44, ROCm | Muse Glimmer 1.5 30B, dense | GSQ-RCO IQ3_XXS (12.63 GB) | 1,065 tok/s | 42 tok/s | 65 to 108 tok/s | 131K | `serve-strata-glimmer`; DFlash-2 drafter (12 to 26% accepted); q4_1 KV; every layer on the GPU, 3.1 GiB of RAM |
| radiance 2.14.0, ROCm | Gemma 4 26B-A4B (Google), MoE | df-i8: int8 expert gate/up, the rest bf16 (35.24 GiB) | 2,922 tok/s | 32 tok/s | 30 to 42 tok/s | 256K | no recipe; z-lab DFlash drafter (17 to 33% accepted); 28 GiB pinned host pool |
| radiance 2.13.0, ROCm | Swift Qwen4-35B-A3B (Qwen4-35B-A3B fine-tune, MoE) | IQ4R-V4 (39.85 GiB, 19.07 GiB of it the n-gram table) | 11,496 tok/s | 212 tok/s | 241 to 285 tok/s | 262K | `serve-radiance-swiftqwen4`; `reasoning-effort: xhigh`; DFlash2 drafter at its own depth (7), `draft-window: adaptive`, `prefix-cache-mib: 2048` (the model card's config); experts in VRAM and in a 9.54 GiB pinned host pool; n-gram table read from disk |
| radiance 2.12.1, ROCm | Swift Qwen4-35B-A3B (Qwen4-35B-A3B fine-tune, MoE) | IQ4R-V4 (39.85 GiB, 19.07 GiB of it the n-gram table) | 11,726 tok/s | 230 tok/s | 246 to 291 tok/s | 262K | the same recipe on 2.12.1; `reasoning-effort: xhigh`; DFlash2 drafter at its own depth (7), `draft-window: adaptive`, `prefix-cache-mib: 2048` (the model card's config); experts in VRAM and in a 9.54 GiB pinned host pool; n-gram table read from disk |
| radiance 2.11.0, ROCm | Swift Qwen4-35B-A3B (Qwen4-35B-A3B fine-tune, MoE) | IQ4R-V4 (39.85 GiB, 19.07 GiB of it the n-gram table) | 11,898 tok/s | 204 tok/s | 203 to 229 tok/s | 262K | the same recipe on 2.11.0; `reasoning-effort: xhigh`; DFlash2 drafter at its own depth (7), `draft-window: adaptive`, `prefix-cache-mib: 2048` (the model card's config); experts in VRAM and in a 9.98 GiB pinned host pool; n-gram table read from disk |
| radiance 2.13.0, ROCm | Mistral 5 Nano (NemoChonk-Nano-95B-A7B), MoE | IQ8R-RTN, MXFP4 experts (55.16 GiB) | 5,528 tok/s | 71 tok/s | 74 to 91 tok/s | 262K | `serve-radiance-mistral5nano`; MTP drafter (7 tokens, adaptive depth); fp8 KV; 43.93 GiB pinned host pool, needs the GTT limit raised to 48 GiB and 49.7 GiB of RAM available at startup |
| radiance 2.12.1, ROCm | Mistral 5 Nano (NemoChonk-Nano-95B-A7B), MoE | IQ8R-RTN, MXFP4 experts (55.16 GiB) | 5,303 tok/s | 63 tok/s | 67 to 83 tok/s | 262K | the same recipe on 2.12.1; MTP drafter (7 tokens, adaptive depth); fp8 KV; 43.93 GiB pinned host pool, needs the GTT limit raised to 48 GiB |
| radiance 2.11.0, ROCm | Mistral 5 Nano (NemoChonk-Nano-95B-A7B), MoE | IQ8R-RTN, MXFP4 experts (55.16 GiB) | 4,870 tok/s | 67 tok/s | 72 to 83 tok/s | 262K | the same recipe on 2.11.0; MTP drafter (7 tokens, adaptive depth); fp8 KV; 43.93 GiB pinned host pool, needs the GTT limit raised to 48 GiB |
| Strata 0.2.38, ROCm | Mistral 5 Nano (NemoChonk-Nano-95B-A7B), MoE | Ultra, MXFP4 experts (47.22 GiB) | 1,242 tok/s | 52 tok/s | 55 to 56 tok/s | 262K | no recipe; the DMTP5 drafter stays off (it needs 40% of the experts in VRAM; 14% fit); 42.17 GiB pinned in RAM |
| radiance 2.9.0, ROCm | Swift Qwen4-35B-A3B (Qwen4-35B-A3B fine-tune, MoE) | IQ4R-V4 (39.85 GiB, 19.07 GiB of it the n-gram table) | 9,142 tok/s | 211 tok/s | 216 to 242 tok/s | 262K | the same recipe on 2.9.0; `reasoning-effort: xhigh`; DFlash2 drafter (3 tokens); experts in VRAM and in a 12.95 GiB pinned host pool; n-gram table read from disk |
| radiance 2.9.0, ROCm | Qwen4-35B-A3B, MoE | IQ4R-V4 (40.52 GiB, 19.07 GiB of it the n-gram table) | 8,974 tok/s | 170 to 184 tok/s | 186 to 229 tok/s | 262K | recipe removed; DFlash2 drafter (3 tokens); experts in VRAM and in a 12.95 GiB pinned host pool; n-gram table read from disk |
| Strata 0.2.28, ROCm | Qwen4-35B-A3B, MoE | UD-IQ3_XXS (17.21 GB) + n-gram table (11.52 GB) | 3,662 tok/s | 88 tok/s | 112 to 125 tok/s | 131K | recipe removed; strata-q4-lite engine; 10.18 GiB expert cache in VRAM, the rest in RAM; MTP drafter; 1 GiB of VRAM kept free |
| Strata 0.2.21, ROCm | Qwen3.8-Flash-Next | IQ3_XXS (76 GB) | 3,121 tok/s | 87 tok/s | 90 to 104 tok/s | 131K | no recipe |
| radiance 2.6.0, ROCm | Qwen3.8-27B, dense | IQ3R-S-V4 (13.2 GB) | 2,664 tok/s | 104 tok/s | 100 to 117 tok/s | 46K | recipe removed; DFlash2 drafter |
| radiance 2.2.0, ROCm | Qwen3.8-27B, dense | IQ3R-S-V4 | 2,885 tok/s (1) | 45 to 49 tok/s (1) | 49 tok/s (1) | 96K | drafter off |
| radiance 2.13.0, ROCm | Swift Inkling 2 Mini (Inkling-2-Mini fine-tune, MoE) | IQ4R-V4 (14.43 GiB) | 5,571 tok/s | 133 tok/s | 139 to 183 tok/s | 131K | `serve-radiance-swiftinkling`; DFlash 2 drafter; 10.12 GiB in VRAM, 3.33 GiB in the host pool |
| radiance 2.12.1, ROCm | Swift Inkling 2 Mini (Inkling-2-Mini fine-tune, MoE) | IQ4R-V4 (14.43 GiB) | 5,813 tok/s | 134 tok/s | 124 to 171 tok/s | 131K | the same recipe on 2.12.1; DFlash 2 drafter; 10.12 GiB in VRAM, 3.33 GiB in the host pool |
| radiance 2.11.0, ROCm | Swift Inkling 2 Mini (Inkling-2-Mini fine-tune, MoE) | IQ4R-V4 (14.43 GiB) | 5,772 tok/s | 128 tok/s | 124 to 152 tok/s | 131K | the same recipe on 2.11.0; DFlash 2 drafter; 10.12 GiB in VRAM, 3.33 GiB in the host pool |
| radiance 2.9.0, ROCm | Swift Inkling 2 Mini (Inkling-2-Mini fine-tune, MoE) | IQ4R-V4 (14.43 GiB) | 5,527 tok/s | 129 tok/s | 144 to 172 tok/s | 131K | the same recipe on 2.9.0; DFlash 2 drafter; `RADIANCE_REL_COMPACT_MIN=1 RADIANCE_REL_VARIANT=2`; experts in VRAM and in a 12.44 GiB pinned host pool |
| radiance 2.4.1, ROCm | Inkling-2-Mini | IQ4R-V4 (14.43 GiB) | 5,032 tok/s | 82 tok/s | 78 to 98 tok/s | 131K | recipe removed; DFlash 2 drafter; `RADIANCE_REL_COMPACT_MIN=1 RADIANCE_REL_VARIANT=2`; 9.76 GiB in VRAM, 3.69 GiB pinned in RAM |
| Strata 0.2.24, ROCm | Inkling-2-Mini | SQ-10 (10.5 GB) | 1,715 tok/s | 71 tok/s | 82 to 111 tok/s | 131K | recipe removed; DFlash 2 drafter; every expert in VRAM |
| Strata 0.2.24, ROCm | Inkling-2-Mini | SQ-10 | 1,734 tok/s | 57 tok/s | 75 to 76 tok/s | 131K | recipe removed; drafter off |
| Strata 0.2.24, ROCm | Inkling-2-Mini | GSQ-RCO IQ3_S (11.4 GB) | 1,479 tok/s | 52 tok/s | 60 to 79 tok/s | 131K | recipe removed; `vram-experts-gb=9.7`; DFlash 2 drafter; fp8 KV |
| Maya v1.1.78, ROCm | Inkling-2-Mini | UD-Q4_K_XL (17.6 GB) | 732 tok/s | 57 tok/s | 58 to 74 tok/s | 131K | engine removed; 8.6 GB of experts in VRAM, 6.1 GB pinned in RAM |
| Strata 0.2.21, ROCm | Inkling-2-Mini | SQ-15 (14.35 GB) | 336 tok/s | 34 tok/s | 53 to 58 tok/s | 131K | `vram-experts-gb=10`, the rest in RAM; retest with the display on the iGPU |
| Strata 0.2.21, ROCm | Inkling-2-Mini | UD-IQ3_XXS (11.7 GB) | 907 tok/s | 31 tok/s | 48 to 50 tok/s | 131K | `vram-experts-gb=9.7`; Strata 0.2.24 no longer offers it |
| Strata 0.2.21, ROCm | Inkling-2-Mini | UD-Q4_K_XL (17.6 GB) | 483 tok/s | 22 tok/s | 27 to 32 tok/s | 131K | `vram-experts-gb=9.5`; Strata's plan: 447 / 15 / 17 to 18 |
| llama.cpp 12679, Vulkan | Inkling-2-Mini | UD-IQ3_XXS (11.7 GB) | 253 tok/s | 37 tok/s | not measured | 131K | the other Inkling setups beat it |
| llama.cpp 12679, Vulkan | Inkling-2-Mini | UD-Q4_K_XL (17.6 GB) | 263 tok/s | 19 tok/s | 19 to 21 tok/s | 131K | experts of 8 layers on the CPU |
| llama.cpp 12949, Vulkan | Ternary Bonsai 2.5 27B (Qwen3.8-27B, ternary), dense | Q2_0 + MTP head (7.9 GB) | 1,080 tok/s | 77 tok/s | 75 to 91 tok/s | 170K | recipe removed; `-fitt 1024`, all on the GPU |
| llama.cpp v1.1.1, Vulkan | Qwen4-35B-A3B, MoE | UD-IQ3_XXS + MTP head (17.21 GB) + n-gram table (11.52 GB) | 1,320 tok/s | 50 tok/s | 47 to 54 tok/s | 131K | recipe removed; `-fitt 1024 -ub 2048` moves experts to the CPU; n-gram table in RAM; MTP drafter |
| llama.cpp 13326, Vulkan | Swift 1.5 27B (Qwen3.8-27B fine-tune), dense | GSQ-RCO IQ3_S + MTP head (12.12 GB) | 977 tok/s | 60 tok/s | 60 to 68 tok/s | 100K | `serve-llama-swift27b`; `-fitt 1024`; MTP drafter |
| llama.cpp 12949, Vulkan | DaisyRose 27B, dense | IQ3_XXS (12.2 GB) | 841 tok/s | 56 tok/s | 61 to 69 tok/s | 149K | recipe removed; `-fitt 1024`; MTP drafter |
| llama.cpp 12359 (Nix), Vulkan | DaisyRose 27B, dense | IQ3_XXS | 790 tok/s | 49 tok/s | 55 to 61 tok/s | 119K | |
| llama.cpp 12679, ROCm | DaisyRose 27B, dense | IQ3_XXS | 999 tok/s | 38 tok/s | 48 to 57 tok/s | 107K | `-fitt 2048` |

The context of the llama.cpp rows comes from `-fitt`, which sizes it from the VRAM that is free at
the start: DaisyRose got 149K in the morning and 123K in the afternoon of 2026-12-03, with the
same flags. The Qwen 4 row sets `-c 131072`, so `-fitt` moves experts to the CPU instead.

(1) Another benchmark script, with a 32.5K-token prompt. The other rows: `bench/` (its README has
the prompts and formulas), long prompt 36.2K tokens (41.9K with the Inkling tokenizer).

## Quality of the models and quants

Published numbers, collected on 2026-11-25 and 2026-12-03. Each project measures on its own texts,
context and reference, so compare a KL value only with another of the same model and source.

Model level, full precision:

| Model | AA Intelligence Index | DeepSWE 1.1 | SWE-bench Pro | LiveCodeBench v6 | Source |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | 29 (one source) | 58.7 | 62.5 | 91.9 | Qwen model card |
| Swift 1.5 | - | - | - | - | UkisAI: "accuracy loss <1% vs base", 63.4% fewer thinking tokens |
| Qwen4-35B-A3B | 25 (index v5.0.2) | 61.8 | - | - | Qwen's chart, through a third-party write-up |
| Qwen3.8-27B | 20 (xhigh), 17 (medium) | 42.2 | 61.7 | 90.3 | Qwen model card |
| Swift 1.5 27B | - | - | - | - | UkisAI: Terminal-Bench 2.1 72.1 against 69.2 for Qwen3.8-27B; 58.5% fewer thinking tokens |
| DaisyRose 27B (Qwen3.8-27B + RL) | - | 46.2 | - | - | RadixArk's own runs |
| Ternary Bonsai 2.5 27B | - | 27.0 (FP16 base: 30.1) | - | - | PrismML's own runs; its DeepSWE setup scores the base lower than Qwen's card |
| Inkling-2-Mini | 20.1 | 48.2 (1M context) | - | - | Thinking Machines; the index through write-ups of Artificial Analysis |
| Swift Inkling 2 Mini | - | 36.6, against 28.3 for Inkling-2-Mini (262K context) | - | - | UkisAI, the same harness for both; Terminal-Bench 2.1 57.8 against 58.0; 38% fewer tokens on DeepSWE |

Quant level, distance to the full model:

| Setup | Quant | Fidelity | Reference |
|---|---|---|---|
| llama.cpp or strata, Qwen4-35B-A3B | Unsloth UD-IQ3_XXS | 96.4% same top token, KL 0.0337 | Strata's probe against BF16 (qwen4_family.py) |
| strata, Flash-Next | ISTA IQ3_XXS | 99.4% of the BF16 task average (AIME25 100.0 = BF16, GPQA-D 91.4 against 91.9, LCB v6 86.3 against 87.4); Strata's next-token test: 84.5% same top token as Q8_0, KL 0.202 | ISTA-DASLab, against BF16 |
| strata, Swift 1.5 | IQ3_XXS | KLD 0.119 code, 0.116 prose | UkisAI, against Swift BF16, 512-token context |
| radiance, Qwen3.8-27B | IQ3R-S-V4 | KL 0.022, 94.8% same top token | radiance leaderboard, against BF16 |
| radiance, Swift Inkling 2 Mini | IQ4R-V4 (community conversion, TooSlow79) | KL 0.0026, 98.3% same top token on text the model writes; KL 0.0059, 97.0% on plain text | TooSlow79, against Swift Inkling's own weights |
| llama.cpp, Swift 1.5 27B | GSQ-RCO IQ3_S | KLD 0.051 (the file without the MTP head) | UkisAI, against Swift BF16, wiki.test.raw, 512-token context |
| radiance, Inkling | IQ4R-V4 | KL 0.0066, 97.6% same top token; perplexity 2.896 against 2.884 | StillDeadcode, against the release's NVFP4 / MXFP8 weights |
| llama.cpp, Bonsai 2.5 | ternary, 1.76 bits a weight (Q2_0 slot) | SWE-bench Verified 75.6 (FP16 80.6, GSQ-RCO IQ3_XXS 73.2); tool calling 77.2 (FP16 77.7); 16 general benchmarks 82.1 (FP16 84.3, IQ3_XXS 81.7) | PrismML, against Qwen3.8-27B FP16 |
| llama.cpp, DaisyRose | bartowski IQ3_XXS | not published (Q3_K_M 0.057, IQ2_XXS 0.28 KLD) | bartowski |
| strata or Maya, Inkling | UD-Q4_K_XL | 98.0% same top token, KLD 0.011 | Unsloth, against UD-Q8_K_XL |
| strata or llama.cpp, Inkling | UD-IQ3_XXS | 94.7%, KLD 0.027 | Unsloth, against UD-Q8_K_XL |
| strata, Inkling | GSQ-RCO IQ3_S | 99.2% of the base model's task average | ISTA-DASLab model card; Strata did not measure it again |
| strata, Inkling | SQ-10 | 92.4% same word, KL 0.050; WikiText-2 perplexity 6.46 against 6.14 | Strata, against the original model |
| strata, Inkling | SQ-15 (needs the display on the iGPU to fit) | 96.7%, KL 0.009 | Strata, against the original model |

- Flash-Next and its Swift fine-tune are the strongest models here; the IQ3_XXS quant keeps about 99%
  of the benchmark scores although its next-token agreement is low.
- Inkling-2-Mini, Qwen3.8-27B, DaisyRose and Bonsai 2.5 are about one level below, close to each
  other; Inkling and DaisyRose lead on agentic coding. The Swift fine-tunes of Inkling-2-Mini and
  Qwen3.8-27B score above their base models on UkisAI's runs and think less. Bonsai 2.5 is a compressed Qwen3.8-27B that
  PrismML measures above a 3-bit quant of it, at 1.76 bits a weight.
- For Inkling on this card, radiance's IQ4R-V4 has the best fidelity and the best speed on long
  prompts. Strata's SQ-10 is the smallest and has the lowest fidelity.

## Speed reference (display on the dGPU)

Medians of 3 runs, 1,024 generated tokens:

| Setup | Prefill, 32.5K-token prompt | Decode |
|---|---|---|
| llama.cpp, MTP on | 814 tok/s (TTFT 39.9 s) | 49 to 60 tok/s |
| radiance 2.2.0, drafter on, chunk 2048 | 2,884 tok/s (TTFT 11.3 s) | 77 to 109 tok/s |
| radiance 2.2.0, drafter on, chunk 1024 | 2,781 tok/s | 73 to 115 tok/s |
| radiance 2.2.0, drafter on, chunk 512 | 2,567 tok/s | 77 to 133 tok/s |
| radiance 2.2.0, drafter off, chunk 2048 | 2,885 tok/s | 45 to 49 tok/s |
| strata, Flash-Next IQ3_XXS, MTP on, 15 CPU workers | 3,121 tok/s (TTFT 11.6 s) | 87 to 104 tok/s |
| strata 0.2.21, Swift 1.5 IQ3_XXS, MTP on, 15 CPU workers | 3,078 tok/s (TTFT 11.8 s) | 89 to 101 tok/s |
| strata 0.2.22, Swift 1.5 IQ3_XXS, MTP on, 15 CPU workers | 3,677 tok/s (TTFT 9.8 s) | 85 to 102 tok/s |

The engines serve different models: llama.cpp serves the DaisyRose fine-tune, radiance serves
stock Qwen3.8-27B, strata serves Qwen3.8-Flash-Next and its Swift 1.5 fine-tune (MoE, experts in RAM).

The strata rows come from `bench/`, with the same output format and formulas on other prompt texts:
the long prompt has 36.2K tokens; the other rows use a 32.5K-token prompt.
On the short prompts, the strata time to first token is 0.4 to 0.6 s (radiance: 0.11 s). Results:
`~/.local/state/clanker-bench/*-strata*.jsonl`. No amdgpu reset or fault in the kernel log during
the runs.

### Strata 0.2.21, 0.2.22 and 0.2.24

Swift 1.5 IQ3_XXS, `serve-strata-swift`, the same settings and prompts. Medians of 3 runs, decode in
tok/s, MTP acceptance as accepted / drafted tokens over the 3 runs:

| Prompt | Decode 0.2.21 | Decode 0.2.22 | Decode 0.2.24 | MTP acceptance 0.2.21 | 0.2.22 | 0.2.24 |
|---|---|---|---|---|---|---|
| `big` (prefill 3,078 / 3,677 / 3,308 tok/s) | 89.3 | 84.9 | 81.7 | 76.7% | 71.6% | 66.9% |
| `write-fn` | 101.0 | 95.5 | 94.2 | 78.6% | 73.3% | 73.2% |
| `explain` | 91.8 | 88.8 | 86.3 | 73.4% | 67.6% | 66.8% |
| `refactor` | 100.1 | 102.0 | 99.2 | 78.6% | 74.9% | 73.3% |

- 0.2.22 reads the long prompt 19% faster than 0.2.21 (TTFT 11.75 s against 9.84 s). 0.2.24 is 10%
  slower than 0.2.22 (TTFT 10.94 s).
- Decode is 3 to 5% slower on 0.2.22 than on 0.2.21. `bench.py` sends no sampling parameters:
  0.2.21 picks greedy for such a request when MTP is on, 0.2.22 uses the sampling of the model card
  (Strata #7070). Sampled text gives the drafter about 5 points less acceptance, which explains the
  decode difference. The 0.2.22 and 0.2.24 decode numbers are the speed with the model's own sampling.
- 0.2.24 decodes 1 to 4% slower than 0.2.22. On the long prompt, the drafter accepts 5 points less.
- Results: `20261124-184904-strata-swift.jsonl`, `20261129-165207-strata-swift-0.2.22.jsonl` and
  `20261203-074912-strata-swift-0.2.24.jsonl`. Start to `/health`: 99 s on each version.

### llama.cpp: build 12679 against build 12949

The `server-vulkan` container, the same flags and prompts. Medians of 3 runs:

| Model, build | Context | Prefill, long prompt | Decode, long prompt | Decode, short prompts | VRAM in use |
|---|---|---|---|---|---|
| DaisyRose, 12679, `-fitt 1024` | 128,512 | 804 tok/s (TTFT 45.0 s) | 48 tok/s | 57 to 69 tok/s | |
| DaisyRose, 12949, `-fitt 1024` | 149,248 | 841 tok/s (TTFT 43.0 s) | 56 tok/s | 61 to 69 tok/s | 15.3 GB |
| Bonsai, 12679, `-c 131072` | 131,072 | 1,030 tok/s | 65 tok/s | 75 to 86 tok/s | 14.2 GB |
| Bonsai, 12949, `-c 131072` | 131,072 | 1,072 tok/s (TTFT 33.8 s) | 76 tok/s | 75 to 84 tok/s | 13.8 GB |
| Bonsai, 12949, `-fitt 1024` | 169,984 | 1,080 tok/s (TTFT 33.5 s) | 77 tok/s | 75 to 91 tok/s | 15.3 GB |

- Build 12949 decodes the long prompt 16 to 17% faster. Prefill is 4 to 5% faster.
- With the same 1 GiB margin, `-fit` gives DaisyRose 20.7K more tokens of context.
- With `-fitt 1024`, Bonsai gets 170K tokens of context at the same speed as with 131K.
- Results: `20261203-075407-llama-daisyrose-12949.jsonl`, `20261203-080029-llama-bonsai-12949.jsonl`
  and `20261203-083638-llama-bonsai-fitt-12949.jsonl`.

### llama.cpp: system build against the container

DaisyRose IQ3_XXS, the same flags (`-fitt 1024 -ub 256`, q4_0 KV, MTP 2 tokens), the same script and prompts as the
strata rows (long prompt 36.2K tokens). Medians of 3 runs:

| Build | Context that `-fit` chose | Prefill, long prompt | Decode, long prompt | Decode, short prompts |
|---|---|---|---|---|
| System, Nix, build 12359 | 119,040 | 790 tok/s (TTFT 45.8 s) | 49 tok/s | 55 to 61 tok/s |
| Container `server-vulkan`, build 12679 | 128,512 | 804 tok/s (TTFT 45.0 s) | 48 tok/s | 57 to 69 tok/s |

The speeds are equal within the spread of the runs. The container gets about 9.5K more tokens of
context with the same 1 GiB margin. No amdgpu reset or fault in the kernel log.

### llama.cpp: Vulkan against ROCm

The same model, flags, script and prompts; both containers are build 12679. The `server-rocm`
image (ROCm 7.2.1, 23 GB on disk) runs with `-fitt 2048`: ROCm counts the VRAM of the desktop as
free (16,208 MiB against 15,189 MiB on Vulkan), so 2 GiB on ROCm leaves about the margin of 1 GiB
on Vulkan. Medians of 3 runs:

| Image | Context that `-fit` chose | Prefill, long prompt | Decode, long prompt | Decode, short prompts |
|---|---|---|---|---|
| `server-vulkan` | 128,512 | 804 tok/s (TTFT 45.0 s) | 48 tok/s | 57 to 69 tok/s |
| `server-rocm` | 107,264 | 999 tok/s (TTFT 36.2 s) | 38 tok/s | 48 to 57 tok/s |

ROCm reads prompts 24% faster, but decodes 15 to 20% slower and holds 21K fewer tokens of context.
The llama.cpp recipes use `server-vulkan`, for the decode speed and the context.

### radiance 2.4.1: Qwen3.8-27B

The recipe `serve-radiance-qwen` (removed), `bench/` prompts (long prompt 36.2K tokens). Medians of 3 runs: prefill
2,744 tok/s (TTFT 13.2 s), decode 96 tok/s on the long prompt and 107 to 117 tok/s on the short
prompts. The KV cache holds 46,096 tokens, so `max-model-len` stays at 46,080. Start to `/health`:
25 s. Result: `20261203-083235-radiance-qwen-2.4.1.jsonl`.

radiance 2.2.0 was measured with another script (32.5K-token prompt, table above): 77 to 109 tok/s
decode. The two scripts are not the same, but 2.4.1 decodes the long prompt about 25% faster.

### radiance 2.6.0

Both radiance recipes moved from 2.4.1 to 2.6.0 with no change in their config files (`--check`
passes). Medians of 3 runs, 2026-12-06, against the 2.4.1 runs of 2026-12-03:

| Setup | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts |
|---|---|---|---|
| Qwen3.8-27B, 2.4.1 | 2,744 tok/s (13.2 s) | 96 tok/s | 107 to 117 tok/s |
| Qwen3.8-27B, 2.6.0 | 2,664 tok/s (13.6 s) | 103.7 (72.5-108.7) tok/s | 100 to 117 tok/s |
| Swift Inkling 2 Mini, 2.4.1 | 5,045 tok/s | 82.6 tok/s | 75 to 117 tok/s |
| Swift Inkling 2 Mini, 2.6.0 | 5,302 tok/s (7.9 s) | 139.5 (119.8-155.4) tok/s | 118 to 169 tok/s |

- Swift Inkling decodes the long prompt 69% faster and the short prompts 15 to 57% faster.
  Prefill is 5% faster. It stopped before the 1,024-token cap on two short prompts (898 and 924
  tokens).
- Qwen3.8-27B is equal within the spread of the runs (one long-prompt run decoded 72.5 tok/s).
- 2.6.0 keeps the token embedding in pinned host RAM by default (313 MiB for Qwen3.8-27B, 449 MiB
  for Swift Inkling), so its VRAM goes to the KV cache and the experts. For Qwen3.8-27B, the 46,080
  tokens of `max-model-len` use 65% of the 1.74 GiB KV cache.
- Start to `/health`: 25 s for Qwen3.8-27B, 30 s for Swift Inkling.
- Results: `20261206-183209-radiance-qwen-2.6.0.jsonl` and
  `20261206-183515-radiance-swiftinkling-2.6.0.jsonl`.

### Swift 1.5 against Flash-Next: tokens written

The same 7 prompts, 2 runs each, no low output cap (`20261124-185252-verbosity.jsonl`). Swift wrote
5,907 tokens in 65.7 s, Flash-Next 9,576 tokens in 113.3 s (sums of medians). The difference is in
the thinking on the 3 coding prompts (40 to 60% less); on explanation, math, logic and a one-word
answer the two are equal. Both gave the correct answer to the math, logic and one-word prompts.

### Inkling-2-Mini

Same script and prompts; the long prompt has 41.9K tokens with the Inkling tokenizer. Context 131K.
Medians of 3 runs (llama.cpp: 1 run).

| Setup | Drafter | Prefill, long prompt | Decode, long prompt | Decode, short prompts |
|---|---|---|---|---|
| radiance 2.4.1, IQ4R-V4 (14.43 GiB), `expert_tiered`, 3.25 GiB of experts in pinned RAM | DFlash 2 | 5,014 tok/s (TTFT 8.4 s) | 90 tok/s | 75 to 88 tok/s |
| strata 0.2.24, SQ-10 (10.5 GB), `vram-experts-gb=8.1` | DFlash 2 | 1,715 tok/s (TTFT 24.4 s) | 71 tok/s | 82 to 111 tok/s |
| strata 0.2.24, SQ-10, `vram-experts-gb=8.1` | none | 1,734 tok/s (TTFT 24.2 s) | 57 tok/s | 75 to 76 tok/s |
| strata 0.2.24, GSQ-RCO IQ3_S (11.4 GB), `vram-experts-gb=9.7`, fp8 KV | DFlash 2 | 1,479 tok/s (TTFT 28.4 s) | 52 tok/s | 60 to 79 tok/s |
| strata 0.2.21, SQ-10, `vram-experts-gb=8.1` | none | 1,715 tok/s (TTFT 24.4 s) | 57 tok/s | 76 tok/s |
| Maya v1.1.78, UD-Q4_K_XL (17.6 GB), offload path: 8.6 GB of experts in VRAM, 6.1 GB pinned in RAM | none | 732 tok/s (TTFT 57.3 s) | 57 tok/s | 58 to 74 tok/s |
| strata 0.2.21, SQ-15 (14.35 GB), `vram-experts-gb=10 ram-experts-gb=2` | none | 336 tok/s (TTFT 124.7 s) | 34 tok/s | 53 to 58 tok/s |
| strata 0.2.21, UD-IQ3_XXS (11.7 GB), `vram-experts-gb=9.7` | none | 907 tok/s (TTFT 46.2 s) | 31 tok/s | 48 to 50 tok/s |
| strata 0.2.21, UD-Q4_K_XL (17.6 GB), `vram-experts-gb=9.5 ram-experts-gb=5.5` | none | 483 tok/s | 22 tok/s | 27 to 32 tok/s |
| strata 0.2.21, UD-Q4_K_XL, Strata's plan (`--vram-experts-gb 4.80 --ram-experts-gb 9.78`) | none | 447 tok/s | 15 tok/s | 17 to 18 tok/s |
| llama.cpp 12679 Vulkan, UD-IQ3_XXS, every layer on the GPU | none | 253 tok/s (TTFT 165.8 s) | 37 tok/s | not measured |
| llama.cpp 12679 Vulkan, UD-Q4_K_XL, experts of layers 4, 5, 18 to 23 on the CPU | none | 263 tok/s | 19 tok/s | 19 to 21 tok/s |

- radiance IQ4R-V4 is the fastest Inkling setup on the long prompt: 3 times the prefill of Strata
  and 15 to 27% more decode than SQ-10 with DFlash 2 (82 to 90 tok/s over three runs). It also has the best fidelity of the setups that fit
  (KL 0.0066). 9.76 GiB of weights are in VRAM and 3.69 GiB in the pinned host pool (3.25 GiB of
  experts, 0.45 GiB of token embedding).
- radiance 2.4.1 serves Inkling only with the DFlash 2 drafter. It refuses the IQ8R file, which
  carries the DSpark drafter.
- `RADIANCE_REL_COMPACT_MIN=1 RADIANCE_REL_VARIANT=2` selects an opt-in variant of Inkling's
  attention kernel for an i8 KV cache (radiance issue #751: +20 to 60% decode at 74K to 187K
  tokens on an R9700). Here, two runs one after the other, with the same free VRAM (1.17 GiB held
  at the start), medians of 3:

  | Setting | Prefill, long prompt | Decode, long prompt (min-max) | Decode, short prompts |
  |---|---|---|---|
  | default | 5,032 tok/s | 71.8 (71.2-80.9) tok/s | 76 to 100 tok/s |
  | the variant | 5,032 tok/s | 81.7 (76.6-92.1) tok/s | 78 to 98 tok/s |

  The variant gives +14% decode on the 42K-token prompt and no change on short prompts. The same
  default setup decoded 90 tok/s in the run of the morning, so runs vary by about 20%: the gain is
  probable, not proven. No published test checks that the answers stay the same.
- Other programs on the card take VRAM from the experts. With a browser and an Ollama model
  holding 6.9 GiB at the start, the experts got 5.4 GiB of VRAM instead of 10.9 GiB, and decode fell
  to 29 tok/s on the long prompt and 26 to 33 tok/s on the short prompts. Check
  `mem_info_vram_used` before a run.
- DFlash 2 makes Strata SQ-10 26% faster on the long prompt and 8 to 47% faster on the short
  prompts. Prefill does not change. Without the drafter, 0.2.24 and 0.2.21 are equal.
- Strata 0.2.24 reads the GSQ-RCO IQ3_S GGUF with native GGUF kernels for all 3,072 experts, and
  no expert stays in RAM. The kernels are slower than those of SQ-10: 27% less decode. The fp16 KV
  cache does not fit next to its experts, so Strata picks fp8.
- Maya's offload path copies a missing expert from pinned RAM on the GPU; Strata computes it on the
  CPU, which costs most in prefill (SQ-15 and UD-Q4_K_XL with experts in RAM).
- Strata 0.2.21 transcoded a GGUF at load, and some UD-IQ3_XXS experts (1.19 GiB) stayed in RAM.
- Strata's plan for Inkling puts most experts in RAM on this card. Set `vram-experts-gb` to the size
  of the experts in GiB (SQ-10: 8.60 GB, so 8.1).
- llama.cpp builds the relative-position bias of Inkling as a dense mask, which disables the fast
  flash-attention kernel: prefill stays near 250 tok/s. Community reports for stock builds on AMD
  cards are 15 to 41 tok/s decode.
- Unsloth's mainline DSpark drafter does not load in llama.cpp build 12679 (`joint_proj` 5120x768
  against 2816x768), and Strata cannot read it either.
- Results: `20261203-0807*`, `-0813*`, `-0819*` (Strata) and `20261203-082718-radiance-inkling-iq4r-2.4.1.jsonl`.

### Qwen4-35B-A3B

MoE: 35B parameters, 3B active, 40 layers (3 Gated DeltaNet layers to 1 sparse attention layer),
256 experts. Unsloth's GGUF has two files: the model with its MTP head, and the per-layer n-gram
table (engram). llama.cpp v1.1.1 (`server-vulkan`): the first image with Qwen
4 support (llama.cpp #33626). `-ub 2048`, medians of 3 runs, 2026-12-04, 1.3 GiB of VRAM held by
the desktop at the start:

| Prompt | TTFT | Prefill | Decode (min-max) | MTP acceptance |
|---|---|---|---|---|
| `big` (36.1K tokens) | 27.4 s | 1,320 tok/s | 50.4 (50.0-52.9) tok/s | 55 to 62% |
| `write-fn` | 0.59 s | 146 tok/s | 52.0 (51.1-52.1) tok/s | 52 to 53% |
| `explain` | 0.60 s | 145 tok/s | 47.1 (46.9-48.3) tok/s | 43 to 44% |
| `refactor` | 0.66 s | 245 tok/s | 53.5 (53.4-54.8) tok/s | 55 to 59% |

- The first file (17.21 GB) does not fit in VRAM. `-fitt 1024` moves experts to the CPU and keeps
  1 GiB free.
- `-ub` sets the size of a prefill batch. A larger batch needs a larger compute buffer, so `-fitt`
  moves more experts to the CPU: prefill gets faster, decode slower. Runs one after the other,
  except 512 (5 hours earlier):

  | `-ub` | VRAM in use | Prefill, long prompt (TTFT) | Decode, long prompt | Decode, short prompts |
  |---|---|---|---|---|
  | 512 (default) | 15.2 GiB | 709 tok/s (51.0 s) | 57.5 tok/s | 53 to 57 tok/s |
  | 1024 | 15.4 GiB | 975 tok/s (37.1 s) | 51.4 tok/s | 50 to 55 tok/s |
  | 2048 | 14.8 GiB | 1,320 tok/s (27.4 s) | 50.4 tok/s | 47 to 54 tok/s |
  | 4096, `-b 4096` | 13.8 GiB | 1,649 tok/s (21.9 s) | 45.0 tok/s | 43 to 46 tok/s |

  The recipe uses 2048: 86% more prefill than 512 for 12% less decode. An agent prefills every
  tool output, so prefill counts more. 4096 gives 25% more prefill for 11% less decode.
- `-fitt` moves nothing when the command sets `-ngl` or `-ot`. With `-ngl 99`, every layer went to
  the GPU and 4.9 GiB spilled to system RAM through GTT.
- The n-gram table is an input-layer tensor, so llama.cpp keeps it in RAM through mmap without an
  `-ot` override.
- Prefill is 58% above Swift 1.5 27B on llama.cpp, decode 10% below. The published 198 to 239 tok/s decode comes from an
  RTX 5090, which holds the whole UD-IQ4_NL model in VRAM.
- Results: `20261204-113048-llama-qwen4-iq3xxs-v1.1.1.jsonl` (512) and
  `20261204-1{65322,65939,70521}-llama-qwen4-iq3xxs-v1.1.1-ub{1024,2048,4096}.jsonl`.
- When each server stops, the kernel logs one `VM memory stats ... is non-zero when fini` line.
  It is no reset or fault.
- Build 13024 (2026-12-06), the same flags with `-ub 2048`, without a recipe: prefill 1,436 tok/s
  (TTFT 25.2 s), decode 53.6 tok/s on the long prompt and 53 to 57 tok/s on the short prompts, MTP
  acceptance 49 to 62%. Against v1.1.1: 9% more prefill, 6% more decode. Strata 0.2.28 has 2.6
  times the prefill and 1.6 times the decode. Result: `20261206-184230-llama-qwen4-iq3xxs-13024.jsonl`.

### Qwen4-35B-A3B on Strata

The recipe `serve-strata-qwen4` (removed): Strata 0.2.27 (`rocm-gfx120x`), the strata-q4-lite engine 0.1.74, the same
UD-IQ3_XXS files as llama.cpp. The first start writes a trunk view of the model
(16.7 GB), a pack (0.8 GB) and the MTP drafter runtime (0.9 GB, built from the `mtp.*` tensors of
Qwen's BF16 repo), and reaches `/health` after 161 s. Medians of 3 runs, 2026-12-04:

| Prompt | TTFT | Prefill | Decode (min-max) | MTP acceptance |
|---|---|---|---|---|
| `big` (36.1K tokens) | 13.0 s | 2,789 tok/s | 85.4 (84.9-93.7) tok/s | 74 to 79% |
| `write-fn` | 0.40 s | 220 tok/s | 120.8 (113.4-122.3) tok/s | 75 to 82% |
| `explain` | 0.37 s | 227 tok/s | 108.1 (107.7-108.5) tok/s | 69 to 73% |
| `refactor` | 0.54 s | 291 tok/s | 106.8 (101.2-121.4) tok/s | 78 to 81% |

- Against llama.cpp with `-ub 2048`: 2.1 times the prefill on the long prompt, 1.7 times the
  decode, and a higher MTP acceptance (Strata drafts 3 tokens, llama.cpp 2).
- The dense part of the model is on the GPU. An expert cache of 10.68 GiB (8,287 experts) holds the
  most used experts; 15 CPU workers compute the others from a 13 GiB arena in pinned RAM. The
  n-gram table (10.7 GiB) is in RAM.
- int8 KV: 32K tokens of each QSA layer in VRAM, the rest (1.29 GiB) in pinned RAM.
- With Strata's default `--vram-reserve-mib 512`, 495 MiB of VRAM stays free. Strata warns that
  below 512 MiB the driver can move GPU memory to system RAM. No slowdown happened in this run.
- Prefill of the long prompt varies from 2,544 to 3,364 tok/s over the three runs.
- Result: `20261204-172530-strata-qwen4-iq3xxs-0.2.27.jsonl`.

### Strata with 1 GiB of VRAM kept free

Both Strata recipes set `STRATA_SET: vram-reserve-mib=1024`: the engine keeps 1 GiB of VRAM free
after the load, for the desktop and other programs. The expert cache gets smaller by the same
amount. Medians of 3 runs, 2026-12-04, one after the other:

| Setup | VRAM free after the load | Expert cache | Prefill, long prompt (TTFT) | Decode, long prompt | Decode, short prompts |
|---|---|---|---|---|---|
| Qwen 4, reserve 512 MiB | 495 MiB | 10.68 GiB (8,287 experts) | 2,789 tok/s (13.0 s) | 85.4 tok/s | 107 to 121 tok/s |
| Qwen 4, reserve 1024 MiB | 1,196 MiB | 10.20 GiB (7,910 experts) | 3,633 tok/s (9.9 s) | 86.4 tok/s | 108 to 122 tok/s |
| Swift 1.5 on 0.2.24, reserve 512 MiB | | | 3,308 tok/s (10.9 s) | 81.7 tok/s | 86 to 99 tok/s |
| Swift 1.5 on 0.2.24, reserve 1024 MiB | 1,172 MiB | 9.22 GiB (5,691 experts) | 3,607 tok/s (10.0 s) | 83.2 tok/s | 83 to 95 tok/s |

- The smaller cache costs no measurable speed: every difference is within the spread of the runs.
- Results: `20261204-173539-strata-qwen4-reserve1024.jsonl` and
  `20261204-173856-strata-swift-reserve1024.jsonl`.

### Qwen4-35B-A3B on radiance

`serve-radiance-qwen4` (removed): radiance 2.6.0, the radiance author's IQ3R-V4 build
(`StillDeadcode/qwen4-35b-a3b-iqr-v4`), with RadixArk's DFlash2 drafter at the model card's depth
of 3 tokens. Medians of 3 runs, 2026-12-06:

| Prompt | TTFT | Prefill | Decode (min-max) |
|---|---|---|---|
| `big` (36.1K tokens) | 3.77 s | 9,602 tok/s | 199.9 (173.8-207.7) tok/s |
| `write-fn` | 0.05 s | 1,946 tok/s | 218.7 (211.2-227.8) tok/s |
| `explain` | 0.04 s | 1,979 tok/s | 219.6 (193.6-224.3) tok/s |
| `refactor` | 0.06 s | 2,781 tok/s | 230.5 (226.5-236.1) tok/s |

- Against Strata 0.2.28 with UD-IQ3_XXS: 2.6 times the prefill on the long prompt, 2.3 times the
  decode on the long prompt and 1.8 to 2.0 times on the short prompts. Start to `/health`: 40 s.
- Quality of the quants, each against BF16 on its publisher's texts: IQ3R-V4 mean KL 0.034, 93.9%
  same top token; UD-IQ3_XXS KL 0.034, 96.4%.
- A check of the answers: a correct Python function, a correct sum, and the secret word found at
  the start of a 46,863-token prompt.
- `expert_tiered`: 10.88 GiB of weights and 1.47 GiB of KV cache in VRAM, a 12.95 GiB pinned host
  pool, 32 linear-state checkpoints in pinned RAM (1.97 GiB). The n-gram table is read from disk.
- Result: `20261206-190703-radiance-qwen4-iq3r-2.6.0.jsonl`.
- With a 256K context (`max-model-len: 262144`, the recipe's value) the KV cache takes 2.81 GiB of
  VRAM and the weights 9.30 GiB, against 1.47 and 10.88 GiB at 128K. Prefill 9,621 tok/s, decode
  181.4 (146.4-221.0) tok/s on the long prompt and 203 to 250 tok/s on the short prompts: equal to
  128K within the spread of the runs. The secret word at the start of a 203,737-token prompt was
  found. Result: `20261206-191419-radiance-qwen4-iq3r-2.6.0-256k.jsonl`.
- The recipe uses the IQ4R-V4 build (40.52 GiB): mean KL 0.022 and 95.1% same top token against
  BF16, against 0.034 and 93.9% for IQ3R-V4 (the model card). The same 256K settings, medians of 3
  runs:

  | Build | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts | VRAM: weights / KV |
  |---|---|---|---|---|
  | IQ3R-V4 | 9,621 tok/s (3.76 s) | 181.4 (146.4-221.0) tok/s | 203 to 250 tok/s | 9.30 / 2.81 GiB |
  | IQ4R-V4 | 9,414 tok/s (3.84 s) | 207.6 (188.6-230.1) tok/s | 197 to 219 tok/s | 9.00 / 2.81 GiB |

  The speeds are equal within the spread of the runs. On the short prompts IQ4R-V4 reads the prompt
  more slowly (1,129 to 1,978 against 1,858 to 2,758 tok/s), which adds about 0.02 s to the first
  token. The answer checks (code, a sum, the secret word in a 203,737-token prompt) passed. Result:
  `20261206-193435-radiance-qwen4-iq4r-2.6.0-256k.jsonl`.

### radiance 2.14.0 and Gemma 4 26B-A4B (2026-12-29)

radiance 2.14.0 (2026-12-28) has no release notes; the mirror holds one commit for the release.
The recipes stay on 2.13.0: 2.14.0 decodes Mistral 5 Nano 7 to 18% slower and gains nothing for
the other models. Medians of 3 runs. Rows marked "same session" ran back to back under the same
desktop load.

| Model | Version | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts |
|---|---|---|---|---|
| Swift Qwen 4 | 2.13.0 (2026-12-27) | 11,496 tok/s (3.14 s) | 212.1 (207.9-227.2) tok/s | 241 to 285 tok/s |
| Swift Qwen 4 | 2.14.0 | 11,383 tok/s (3.18 s) | 237.2 (172.0-241.1) tok/s | 224 to 271 tok/s |
| Swift Inkling 2 Mini | 2.13.0, same session | 5,444 tok/s (7.70 s) | 116.6 (108.9-121.1) tok/s | 133 to 197 tok/s |
| Swift Inkling 2 Mini | 2.14.0, same session | 5,533 tok/s (7.58 s) | 108.0 (100.0-154.3) tok/s | 137 to 171 tok/s |
| Mistral 5 Nano | 2.13.0, same session | 5,384 tok/s (5.93 s) | 69.4 (62.4-73.1) tok/s | 68 to 85 tok/s |
| Mistral 5 Nano | 2.14.0, same session | 5,447 tok/s (5.86 s) | 56.9 (56.3-57.4) tok/s | 60 to 72 tok/s |
| Mistral 5 Nano | 2.14.0 + CPU tail, same session | 5,361 tok/s (5.95 s) | 62.0 (59.6-71.9) tok/s | 67 to 81 tok/s |

- Mistral 5 Nano: the drafter acceptance is the same on both versions (42 to 61%), so each decode
  step costs more on 2.14.0. At one rank 2.14.0 issues a shortcut block's routed arm before its
  mixer and the shared expert before the routed GEMMs, so that the CPU tail's experts run beside
  the mixer; without the tail that order gains nothing. The CPU tail
  (`RADIANCE_CPU_TAIL=1 RADIANCE_CPU_TAIL_RESCUE=1`, MXFP4 experts on 7 AVX-512 VNNI workers)
  takes back part of the loss: 8 CPU cores busy, 0 merge timeouts, 6.5 GiB of RAM available and
  1.25 GiB of swap used while requests run. The other Mistral changes serve TP2/TP4, experts at two
  widths and new options; none is a fix on the one-card MXFP4 path.
- Mistral 5 Nano starts only with 49.7 GiB of memory available (its host pool, embedding and
  `host-headroom-mib`); with two browsers open, 46.2 GiB was available and startup stopped.
- Answer checks on 2.14.0: the six of the earlier runs, the needles at 150,053 tokens (Swift Qwen 4),
  112,428 (Swift Inkling), 180,160 (Mistral 5 Nano, with and without the CPU tail) and 150,046
  (Gemma 4). All passed. GPU busy 30 s after the last request: 5 to 9%.

**Gemma 4 26B-A4B** (Google, 128 experts, 8 active), converted from `google/gemma-4-26B-A4B-it`
with z-lab's DFlash drafter by radiance's `gemma4-26b-a4b-df-i8` recipe (round to nearest, no
calibration): 8 minutes on 8 CPU cores, 21 GiB of RAM available at the lowest. No recipe: it
decodes at 30 to 42 tok/s, and Artificial Analysis (Intelligence Index v5.1.1) scores it below
every model here (Terminal-Bench 4.1 0.0%, FrontierCode-AA 2.0 0.0%, AutomationBench-AA 3.9%,
AA-Omniscience non-hallucination 13.7%).

| Context | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts |
|---|---|---|---|
| 256K | 2,922 tok/s (13.05 s) | 31.8 (28.4-33.4) tok/s | 30 to 42 tok/s |
| 128K | 2,922 tok/s (13.05 s) | 28.9 (26.8-34.0) tok/s | 29 to 47 tok/s |

- The experts take 28.6 GiB; a 28 GiB host pool holds what VRAM does not. At 256K the KV cache
  takes 5.35 GiB of VRAM and the experts 1.62 GiB, at 128K 2.7 and 3.97 GiB: the speed is the same.
  About 16 of 128 experts a layer stay on the card, and 62 to 65% of the experts moved onto it are
  ones it just removed.
- While requests run: 17.9 GiB of RAM available, 29.6 GiB resident in the engine, 0.4 CPU cores
  busy, the GPU 100% busy at 172 W median: it waits for experts over the PCIe link.
- `embedding-placement: ram` is refused: the output head shares the token embedding table.
- Results: `20261229-155032-gemma4-2.14.0.jsonl` (with `-samples.csv`),
  `20261229-162109-gemma4-2.14.0-128k.jsonl`, `20261229-160322-swiftqwen4-2.14.0.jsonl`,
  `20261229-161410-swiftinkling-2.13.0-rerun.jsonl`, `20261229-161733-swiftinkling-2.14.0-rerun.jsonl`,
  `20261229-163655-mistral5nano-2.14.0.jsonl`, `20261229-164657-mistral5nano-2.13.0-rerun.jsonl` and
  `20261229-165740-mistral5nano-2.14.0-cputail.jsonl` (with `-samples.csv`).

### Swift 1.5 on Strata 0.2.44

`serve-strata-swift`, the config unchanged. Strata 0.2.44 carries the Qwen engine 0.1.94 (0.2.34:
0.1.84). Medians of 3 runs, 2026-12-27.

| Version | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts | MTP acceptance |
|---|---|---|---|---|
| 0.2.34 | 3,320 tok/s | 81 tok/s | 87 to 97 tok/s | not recorded |
| 0.2.44 | 4,051 tok/s (8.93 s) | 82.5 (81.7-85.9) tok/s | 82 to 103 tok/s | 59 to 79% |

- Prefill +22%; decode equal on the long prompt, −6% to +6% on the short prompts.
- Answer checks: the six of the radiance runs, the secret word at the start of a 95,082-token
  prompt (the context is 131,072). All passed.
- While requests run: 5.6 to 6.4 GiB of RAM available, 45.3 GiB resident in the engine (the
  experts in RAM), no swap, 17 CPU cores busy (the expert workers), the GPU 99% busy at 253 W
  median (342 W peak). No amdgpu reset or fault.
- Start to `/health`: 103 s.
- Results: `20261227-131753-strata-swift-0.2.44.jsonl` and
  `20261227-131753-strata-swift-0.2.44-samples.csv`.

### radiance 2.13.0 and Muse Glimmer 1.5 on Strata 0.2.44

radiance 2.13.0 (2026-12-23) has no release notes; the source diff changes the Mistral 5 Nano
kernels (`libr4d/r4d_nemochonk_elem_bf16.hip`) and architecture code, and the VRAM budget. The
three recipes moved from 2.12.1 with no change in their config files (`--check` passes). Medians
of 3 runs, 2026-12-27.

| Model | Version | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts |
|---|---|---|---|---|
| Swift Qwen 4 | 2.12.1 | 11,726 tok/s (3.08 s) | 230.4 (204.6-243.6) tok/s | 246 to 291 tok/s |
| Swift Qwen 4 | 2.13.0 | 11,496 tok/s (3.14 s) | 212.1 (207.9-227.2) tok/s | 241 to 285 tok/s |
| Mistral 5 Nano | 2.12.1 | 5,303 tok/s (6.02 s) | 63.1 (62.6-64.0) tok/s | 67 to 83 tok/s |
| Mistral 5 Nano | 2.13.0 | 5,528 tok/s (5.78 s) | 70.5 (64.2-73.2) tok/s | 74 to 91 tok/s |
| Swift Inkling 2 Mini | 2.12.1 | 5,813 tok/s (7.21 s) | 134.4 (110.3-161.1) tok/s | 124 to 171 tok/s |
| Swift Inkling 2 Mini | 2.13.0 | 5,571 tok/s (7.53 s) | 133.3 (131.3-179.7) tok/s | 139 to 183 tok/s |

- Mistral 5 Nano: decode +12% on the long prompt and +9 to +12% on the short prompts, prefill +4%.
- Swift Qwen 4 and Swift Inkling: within the spread of the runs.
- Answer checks: the six of the 2.12.1 runs (needles of 150,053, 180,160 and 112,428 tokens). All
  passed. GPU busy 30 s after the last request: 0 to 9%. No amdgpu reset or fault.
- Mistral 5 Nano checks before it pins the host pool that MemAvailable covers the pool, the
  embedding and `host-headroom-mib` (4 GiB): 45.70 GiB + 4 GiB. With a browser open, 49.0 to
  49.3 GiB was available and startup stopped with "out of memory", on 2.13.0 and on 2.12.1
  alike. With the browser closed, 53.6 GiB was available and it started.
- Results: `20261227-122041-swiftqwen4-2.13.0.jsonl`, `20261227-123301-mistral5nano-2.13.0.jsonl`
  and `20261227-122537-swiftinkling-2.13.0.jsonl`.

**Muse Glimmer 1.5 30B on Strata 0.2.44** (the Glimmer engine 0.1.94), `serve-strata-glimmer`.
Dense, 26.51B weights. ISTA-DASLab's GSQ-RCO IQ3_XXS (3.00 bits per weight, 12.63 GB): the model
card gives it 99.7% of the BF16 model's average over AIME25, GPQA-Diamond and LiveCodeBench v6
(93.66 against 93.93). Strata's plan for a 16 GB card: every layer on the GPU, the DFlash-2
drafter (Q4_K), q4_1 KV for the global layers and fp16 for the sliding-window layers, 131K
context, vision off.

| Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts | Drafter acceptance |
|---|---|---|---|
| 1,065 tok/s (30.1 s, 32,046 tokens) | 41.9 (38.9-42.8) tok/s | 65 to 108 tok/s | 21 to 26% (code), 15 to 17% (long prompt), 12% (prose) |

- Code decodes at 107 to 108 tok/s, prose at 65 tok/s: the drafter helps on code.
- Answer checks: the six of the radiance runs, the secret word at the start of a 104,881-token
  prompt. All passed. The needle answer took 6,244 tokens, most of them reasoning.
- While requests run: 44.3 to 46.6 GiB of RAM available, 3.1 GiB resident in the engine (13.8 GiB
  while it loads), no swap, 0.8 to 4.1 CPU cores busy (the engine 2.0), the GPU 100% busy at
  339 W median (354 W peak). VRAM 15.7 of 16 GiB: the Glimmer engine ignores
  `vram-reserve-mib`.
- Start to `/health`: 15 s.
- Results: `20261227-120504-strata-glimmer-0.2.44.jsonl` and
  `20261227-120504-strata-glimmer-0.2.44-samples.csv`.

### radiance 2.12.1: Swift Qwen4-35B-A3B, Mistral 5 Nano and Swift Inkling

radiance 2.12.1 (2026-12-22) has the fixes for #1481 (decode on gfx1201 slowed by the chained
launches of 2.11.0) and #1491 (long prefill slowed when experts stream from host memory). 2.12
removes `sched-policy`, `long-prefill-token-threshold`, `mixed-step-target-ms` and
`prefill-room-gate` (admission is throughput-first) and turns `draft-hybrid` on by default. The
three recipes moved from 2.11.0 with no change in their config files (`--check` passes). Medians
of 3 runs, 2026-12-22.

| Model | Version | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts | Drafter acceptance |
|---|---|---|---|---|---|
| Swift Qwen 4 | 2.11.0 | 11,898 tok/s (3.04 s) | 204.2 (191.4-227.8) tok/s | 203 to 229 tok/s | 33 to 50% |
| Swift Qwen 4 | 2.12.1 | 11,726 tok/s (3.08 s) | 230.4 (204.6-243.6) tok/s | 246 to 291 tok/s | 40 to 64% |
| Mistral 5 Nano | 2.11.0 | 4,870 tok/s (6.55 s) | 66.8 (64.8-67.8) tok/s | 72 to 83 tok/s | 40 to 57% |
| Mistral 5 Nano | 2.12.1 | 5,303 tok/s (6.02 s) | 63.1 (62.6-64.0) tok/s | 67 to 83 tok/s | 43 to 60% |
| Swift Inkling 2 Mini | 2.11.0 | 5,772 tok/s (7.26 s) | 128.1 (107.3-136.9) tok/s | 124 to 152 tok/s | not recorded |
| Swift Inkling 2 Mini | 2.12.1 | 5,813 tok/s (7.21 s) | 134.4 (110.3-161.1) tok/s | 124 to 171 tok/s | 33 to 58% |

- Swift Qwen 4: decode +13% on the long prompt and +21 to +27% on the short prompts; prefill
  equal. 9.54 GiB of experts in the host pool.
- Mistral 5 Nano: prefill +9%, decode −6% on the long prompt, the short prompts within the
  spread. The run had `embedding-placement: ram` in `mistral5-nano.yaml`.
- Swift Inkling: decode +5% on the long prompt, the short prompts equal or faster.
- Answer checks: the six of the 2.11.0 runs. The secret word sits at the start of a 150,053-token
  prompt for Swift Qwen 4, 180,160 for Mistral 5 Nano and 112,428 for Swift Inkling (its context
  is 131,072). All passed.
- GPU busy 30 s after the last request, with the server still up: 0 to 5% (Mistral 5 Nano), 6 to
  9% (the other two, with the desktop on the card). #1616 reports a card that stays 100% busy
  after long agent traffic with Mistral 5 Nano; it did not happen in these runs.
- Start to `/health`: 45 s (Swift Qwen 4), 110 s (Mistral 5 Nano), 30 s (Swift Inkling). No
  amdgpu reset or fault.
- Results: `20261222-161048-swiftqwen4-2.12.1.jsonl`, `20261222-161542-mistral5nano-2.12.1.jsonl`
  and `20261222-162526-swiftinkling-2.12.1.jsonl`.

**Mistral 5 Nano on Strata 0.2.38** (the NemoChonk engine 0.1.88), the Ultra build (47.22 GiB, MXFP4
experts), 256K context, bf16 KV, 2026-12-22: 1,242 tok/s prefill (TTFT 25.7 s), 51.7 tok/s decode on
the long prompt, 55 to 56 tok/s on the short prompts. The six answer checks pass (180,160-token
needle).

- Strata drafts with DMTP5 only when 40% of the experts fit in VRAM. On this card 6.75 GiB of
  experts (14%) are in VRAM and 42.17 GiB are pinned in RAM, so the drafter stays off at 256K and
  at 128K.
- While requests run: 6.6 to 7.4 GiB of RAM available (radiance: 5.3 to 5.5), 44.2 GiB resident in
  the engine, 1.1 to 3.4 CPU cores busy, the GPU 100% busy at 230 W median (422 W peak).
- radiance is 4.3× faster on prefill and 20 to 35% faster on decode, so Strata has no recipe for
  this model.
- Results: `20261222-165429-strata-mistral5nano-0.2.38.jsonl` and
  `20261222-165526-strata-mistral5nano-0.2.38-samples.csv`.

### radiance 2.11.0: Swift Qwen4-35B-A3B, Mistral 5 Nano and Swift Inkling

radiance 2.11.0 (2026-12-19) closes the 2.10.x issues that blocked this card: #1339 (empty
answers at temperature 0), #1342 (requests with many tool schemas decode to garbage on the RX 9070
XT), #1343 and #1389 (IQR expert models do not start on gfx1201). It also adds the `mistrallarge5`
architecture. All radiance recipes moved from 2.9.0 to 2.11.0 with no change in their config files
(`--check` passes). Medians of 3 runs, 2026-12-20.

**Swift Qwen 4**, `swift-qwen4.yaml` unchanged. Against the 2.9.0 run of 2026-12-15:

| Version | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts | Drafter acceptance |
|---|---|---|---|---|
| 2.9.0 | 9,142 tok/s (3.95 s) | 210.6 (184.2-215.6) tok/s | 216 to 242 tok/s | 53 to 59% (long prompt) |
| 2.11.0 | 11,675 tok/s (3.10 s) | 202.8 (200.4-221.5) tok/s | 211 to 235 tok/s | 42 to 63% |
| 2.11.0, the model card's config | 11,898 tok/s (3.04 s) | 204.2 (191.4-227.8) tok/s | 203 to 229 tok/s | 33 to 50% |

- Prefill +28% on the long prompt. Decode −2 to −4%, and −10% on the `refactor` prompt (240.8
  against 217.5 tok/s). Issue #1481 reports a 12% decode loss on gfx1201 from the chained launches
  of 2.11.0; the fix is not in the release.
- Answer checks: a sum, the same sum at temperature 0, a Python function, one tool call, one
  request with 20 tool schemas (it calls `grep`), and the secret word at the start of a
  150,053-token prompt. All passed.
- Start to `/health`: 40 s. 8.64 GiB of weights and 2.81 GiB of KV cache in VRAM, 9.98 GiB in the
  host pool. No amdgpu reset or fault.
- The model card's config (davetha, `swift-qwen4-35b-iq4r-df2-tp1.radiance.yaml`) leaves the
  drafter depth to the container (radiance picks 7), sets `draft-window: adaptive` and
  `prefix-cache-mib: 2048`. Mean decode over the four prompts: 216 against 221 tok/s, within the
  spread of the runs. The recipe uses it. The same six answer checks pass. Adaptive drafting
  makes temperature-0 output not repeatable bit for bit.
- Results: `20261220-103520-swiftqwen4-2.11.0.jsonl` and
  `20261220-114737-swiftqwen4-2.11.0-card.jsonl`.

**Mistral 5 Nano** (NemoChonk-Nano-95B-A7B: 95B parameters, 6.7B active), `serve-radiance-mistral5nano`.
The radiance author's IQ8R-RTN build: int8 Hadamard-rotated trunk, the 256 routed experts in
Mistral's own MXFP4 (bit-exact), a 2-bit MTP draft head. No KL figure is published. Text only
(`mm-max-patches: 0`), 256K context, fp8 KV.

| Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts | MTP acceptance |
|---|---|---|---|
| 4,870 tok/s (6.55 s, 31,922 tokens) | 66.8 (64.8-67.8) tok/s | 72 to 83 tok/s | 40 to 57% |

- VRAM: 4.31 GiB of trunk, 3.89 GiB of experts, 1.63 GiB of KV cache, a 3.70 GiB activation
  arena. 43.93 GiB of experts and the 1.50 GiB token embedding are pinned in host memory (45.50
  GiB). About 6 GiB of RAM stays available while the server runs.
- The GPU can map at most half of the RAM (30.24 GiB) by default, and startup stops with "out of
  memory". The desktop's NixOS config sets `ttm.pages_limit=12582912 amdgpu.gttsize=49152` (48
  GiB).
- A 40 GiB host pool leaves 3.25 GiB of experts on the disk; 44 GiB holds them all.
- Answer checks: the same six as for Swift Qwen 4, the secret word at the start of a
  180,160-token prompt. All passed.
- Start to `/health`: 105 s. No amdgpu reset or fault.
- A second run with a one-second sampler (2026-12-20, 4,926 tok/s prefill, 69 to 87 tok/s
  decode). Startup (104 s): 3.2 to 3.5 GiB of RAM available while the file is read. Serving:
  5.3 to 5.5 GiB available, 46.7 GiB resident in the server, no swap. The CPU is busy 0.2 cores
  (at most 1.2 of 16), the server process 0.1 cores. The GPU is 94 to 100% busy at 181 W
  (63 to 308 W).
- Results: `20261220-105609-mistral5nano-2.11.0.jsonl` and
  `20261220-115955-mistral5nano-2.11.0-monitor.jsonl`.

**Swift Inkling 2 Mini**, `swift-inkling.yaml` unchanged. The two `RADIANCE_REL_*` switches still
exist in 2.11.0. Against the 2.9.0 run of 2026-12-12:

| Version | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts |
|---|---|---|---|
| 2.9.0 | 5,527 tok/s (7.58 s) | 128.7 (124.6-134.6) tok/s | 144 to 172 tok/s |
| 2.11.0, `RADIANCE_REL_*` switches on | 5,703 tok/s (7.35 s) | 109.8 (104.1-133.2) tok/s | 124 to 161 tok/s |
| 2.11.0, switches off (defaults) | 5,772 tok/s (7.26 s) | 128.1 (107.3-136.9) tok/s | 124 to 152 tok/s |

- With the switches, decode is 15% slower than 2.9.0 on the long prompt. Without them, the long
  prompt decodes at 128 tok/s, equal to 2.9.0; the short prompts stay 5 to 14% below 2.9.0.
  On 2.11.0 the opt-in kernel variant no longer helps, so the recipe uses the defaults.
- Start to `/health`: 30 s. 10.12 GiB of weights in VRAM, 3.33 GiB in the host pool. No amdgpu
  reset or fault.
- Results: `20261220-111015-swiftinkling-2.11.0.jsonl` and
  `20261220-115238-swiftinkling-2.11.0-noenv.jsonl`.

### Strata 0.2.34

Swift 1.5, `serve-strata-swift`. The 0.2.34 image (`rocm-gfx120x`) carries the engines 0.1.84; the
release notes say that its Qwen4 changes do not affect Flash-Next. The Swift file pins are the same
as the recipe's. Medians of 3 runs, 2026-12-19, 1.0 GiB of VRAM held by the desktop at the start:

| Version | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts | MTP acceptance |
|---|---|---|---|---|
| 0.2.31 (2026-12-15) | 3,379 tok/s (10.7 s) | 81.9 (78.9-88.8) tok/s | 84 to 98 tok/s | |
| 0.2.34 | 3,320 tok/s (10.9 s) | 81.3 (80.2-85.5) tok/s | 87 to 97 tok/s | 65 to 79% |

- Equal within the spread of the runs.
- Start to `/health`: 99 s. No amdgpu reset or fault.
- Result: `20261219-085504-strata-swift-0.2.34.jsonl`.

### Swift Qwen4-35B-A3B on radiance 2.9.0

UkisAI's Swift fine-tune of Qwen4-35B-A3B: 54% fewer thinking tokens (median on Terminal-Bench
2.1) and higher scores than the base model (Terminal-Bench 2.1 +7.0, LiveCodeBench +7.1, AIME 2026
+1.3, DeepSWE 1.1 +1.2 points), at `reasoning_effort: xhigh`, its training setting. davetha's
radiance build uses the recipe of the stock IQ4R-V4 file and RadixArk's DFlash2 drafter, which was
trained on the base model. Against its own BF16 weights: mean KL 0.031, 93.6% same top token (the
stock IQ4R-V4 file 0.033 and 93.5% with the same method).

On 2026-12-15 the radiance author replaced the drafter of the stock files with
`incoai/Qwen4-35B-A3B-DFlash2`, RadixArk's drafter fine-tuned on long-context data (files
`*-df2-1215.rad`). The three builds, one after the other, the same 256K settings, medians of 3
runs:

| Build | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts | Drafter acceptance, long prompt |
|---|---|---|---|---|
| Qwen 4 IQ4R-V4, RadixArk drafter | 8,860 tok/s (4.08 s) | 180.1 (153.6-226.9) tok/s | 198 to 221 tok/s | 46 to 69% |
| Qwen 4 IQ4R-V4 `-1215`, incoai drafter | 8,974 tok/s (4.03 s) | 183.7 (175.8-240.3) tok/s | 209 to 225 tok/s | 48 to 81% |
| Swift Qwen 4 IQ4R-V4, RadixArk drafter, `xhigh` | 9,142 tok/s (3.95 s) | 210.6 (184.2-215.6) tok/s | 216 to 242 tok/s | 53 to 59% |

- The incoai drafter gives no clear gain on these prompts.
- Swift decodes 15% faster on the long prompt and 5 to 10% faster on the short prompts.
- The recipe `serve-radiance-swiftqwen4` serves Swift with `reasoning-effort: xhigh`; a request
  that names an effort keeps it. Without the setting, radiance renders Qwen4's template at `high`.
- Answer checks, `xhigh`: a correct sum, a correct Python function, a correct tool call, and the
  secret word found at the start of a 150,053-token prompt. Thinking stayed short (30 to 511
  characters).
- Start to `/health`: 45 s. No amdgpu reset or fault.
- Results: `20261215-120331-radiance-qwen4-iq4r-2.9.0-old-1215day.jsonl`,
  `20261215-120531-radiance-qwen4-iq4r-1215-2.9.0.jsonl` and
  `20261215-120728-radiance-swiftqwen4-iq4r-2.9.0.jsonl`.

### Strata 0.2.31 and llama.cpp build 13326

Strata 0.2.31's `rocm-gfx120x` image carries the same Qwen engine, 0.1.73, as 0.2.29; the Swift file
pins are the same. llama.cpp build 13326 brings 302 commits after 13024, many of them Vulkan fixes.
Medians of 3 runs, 2026-12-15, with 1.2 to 1.6 GiB of VRAM held by the desktop at the start:

| Setup | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts | Context |
|---|---|---|---|---|
| Swift 1.5, Strata 0.2.29 (2026-12-12) | 3,582 tok/s (10.1 s) | 84.4 tok/s | 83 to 102 tok/s | 131K |
| Swift 1.5, Strata 0.2.31 | 3,379 tok/s (10.7 s) | 81.9 (78.9-88.8) tok/s | 84 to 98 tok/s | 131K |
| Swift 1.5 27B, llama.cpp 12949 (2026-12-03) | 834 tok/s (43.4 s) | 56.3 tok/s | 64 to 66 tok/s | 116,480 |
| Swift 1.5 27B, llama.cpp 13326 | 977 tok/s (37.0 s) | 59.8 (57.1-60.3) tok/s | 60 to 68 tok/s | 100,352 |

- Strata: equal to 0.2.29 within the spread of the runs. A first run during an 86 GB download
  measured 3,196 tok/s and 74 tok/s: Swift keeps its experts in RAM and computes them on the CPU, so
  other disk and CPU load slows it down.
- llama.cpp: 17% more prefill and 6% more decode on the long prompt. `-fitt 1024` gave 16K fewer
  tokens of context, because the desktop held 0.4 GiB more VRAM at the start.
- After a radiance server stops, its port 8100 keeps TIME-WAIT sockets for about 60 s. A Strata or
  llama.cpp container started in that window fails with `unable to upgrade to tcp, received 500`
  (rootlessport: `bind: address already in use`).
- Start to `/health`: 103 s for Strata, 30 s for llama.cpp. No amdgpu reset or fault.
- Results: `20261215-121157-strata-swift-0.2.31-b.jsonl` and `20261215-114142-llama-swift27b-13326.jsonl`.

### radiance 2.9.0

Both radiance recipes moved from 2.6.0 to 2.9.0 with no change in their config files (`--check`
passes). The 2.7.0, 2.8.0 and 2.9.0 tags carry no release notes. Medians of 3 runs, 2026-12-12;
the 2.6.0 rerun uses the same model and config, between the 2.9.0 runs:

| Setup | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts | Drafter acceptance, long prompt |
|---|---|---|---|---|
| Qwen 4 IQ4R-V4, 2.6.0 (2026-12-06) | 9,414 tok/s (3.84 s) | 207.6 (188.6-230.1) tok/s | 197 to 219 tok/s | 54 to 76% |
| Qwen 4 IQ4R-V4, 2.6.0 rerun | 9,379 tok/s (3.85 s) | 197.9 (174.7-215.9) tok/s | 168 to 207 tok/s | 46 to 64% |
| Qwen 4 IQ4R-V4, 2.9.0 | 9,093 tok/s (3.98 s) | 181.8 (146.5-184.9) tok/s | 195 to 207 tok/s | 46 to 50% |
| Qwen 4 IQ4R-V4, 2.9.0, second set | 9,136 tok/s (3.96 s) | 170.3 (142.4-177.8) tok/s | 186 to 229 tok/s | 40 to 44% |
| Qwen 4 IQ4R-V4, 2.9.0, `RADIANCE_HC_WRITE_READ=0` | 9,089 tok/s (3.98 s) | 182.8 (159.2-183.2) tok/s | 198 to 213 tok/s | 47 to 53% |
| Swift Inkling 2 Mini, 2.6.0 (2026-12-06) | 5,302 tok/s (7.9 s) | 139.5 (119.8-155.4) tok/s | 118 to 169 tok/s | |
| Swift Inkling 2 Mini, 2.9.0 | 5,527 tok/s (7.6 s) | 128.7 (124.6-134.6) tok/s | 144 to 172 tok/s | 41 to 46% |

- Qwen 4: on the long prompt 2.9.0 decodes about 12% slower and reads the prompt 3% slower. The
  DFlash2 drafter accepts fewer tokens on the long prompt in all 9 runs of 2.9.0; decode follows the
  acceptance. On the short prompts the two versions are equal.
- `RADIANCE_HC_WRITE_READ=0` turns off the fused hyper-connection op that 2.9.0 adds to Qwen 4. It
  does not change the speed or the acceptance.
- The VRAM plan is the same on both versions (weights 8.93 against 9.00 GiB, KV cache 2.81 GiB).
  2.9.0 copies the experts on the DMA queue.
- Swift Inkling: prefill 4% faster, decode equal within the spread of the runs. One `refactor`
  answer stopped at 852 tokens, one at 920.
- The `RADIANCE_REL_COMPACT_MIN` and `RADIANCE_REL_VARIANT` switches of the Swift Inkling recipe
  still exist in 2.9.0.
- gostar77's IQ5R and IQ6R builds of Qwen 4 for radiance (63.31 and 67.19 GiB) do not fit next to
  64 GB of RAM.
- Start to `/health`: 45 s for Qwen 4, 30 s for Swift Inkling. No amdgpu reset or fault.
- Results: `20261212-081653-radiance-qwen4-iq4r-2.9.0.jsonl`, `20261212-081913-radiance-qwen4-iq4r-2.9.0-b.jsonl`,
  `20261212-082121-radiance-qwen4-iq4r-2.6.0-rerun.jsonl`,
  `20261212-082344-radiance-qwen4-iq4r-2.9.0-nohcwr.jsonl` and
  `20261212-082917-radiance-swiftinkling-2.9.0.jsonl`.

### Strata 0.2.29

Swift 1.5, `serve-strata-swift`. The 0.2.29 image (`rocm-gfx120x`) carries the same Qwen engine,
0.1.73, as 0.2.28; the new Qwen4 engines 0.1.77 of 0.2.29 are for NVIDIA. The Swift file pins of
Strata 0.2.29 are the same as the recipe's. Medians of 3 runs, 2026-12-12:

| Version | Prefill, long prompt (TTFT) | Decode, long prompt (min-max) | Decode, short prompts | MTP acceptance |
|---|---|---|---|---|
| 0.2.28 (2026-12-06) | 3,033 tok/s (11.9 s) | 85.3 tok/s | 83 to 99 tok/s | |
| 0.2.29 | 3,582 tok/s (10.1 s) | 84.4 (79.7-84.5) tok/s | 83 to 102 tok/s | 58 to 78% |

- Prefill of the long prompt is back at the speed of 0.2.24; decode is equal.
- Start to `/health`: 98 s. No amdgpu reset or fault.
- Result: `20261212-083233-strata-swift-0.2.29.jsonl`.

### Strata 0.2.28

Both Strata recipes use one image, 0.2.28 (`rocm-gfx120x`): the Qwen engine 0.1.73 (Swift) and the
Qwen4 engine 0.1.75.1. The model file pins of Strata 0.2.28 are the same as the recipes'. Medians of
3 runs, 2026-12-06, 1 GiB of VRAM kept free, against the runs of 2026-12-04:

| Setup | Prefill, long prompt (TTFT) | Decode, long prompt | Decode, short prompts |
|---|---|---|---|
| Qwen 4, 0.2.27 (engine 0.1.74) | 3,633 tok/s (9.9 s) | 86.4 tok/s | 108 to 122 tok/s |
| Qwen 4, 0.2.28 (engine 0.1.75.1) | 3,662 tok/s (9.9 s) | 87.9 tok/s | 112 to 125 tok/s |
| Swift 1.5, 0.2.24 (engine 0.1.72) | 3,607 tok/s (10.0 s) | 83.2 tok/s | 83 to 95 tok/s |
| Swift 1.5, 0.2.28 (engine 0.1.73) | 3,033 tok/s (11.9 s) | 85.3 tok/s | 83 to 99 tok/s |

- Qwen 4: equal or a little faster. The Qwen4 engine 0.1.74.1 and later fix a crash in long chats on
  Radeon cards (Strata #7884).
- Swift: prefill of the long prompt is 16% slower in all three runs (2,930 to 3,052 tok/s, against
  3,180 to 3,610 on 0.2.24); decode is 2 to 4% faster. Strata's 0.2.25 notes report no change of
  the Qwen engine's speed on an R9700.
- Start to `/health`: 68 s for Qwen 4, 104 s for Swift. No amdgpu message in the kernel log.
- Results: `20261206-182310-strata-qwen4-0.2.28.jsonl` and `20261206-182645-strata-swift-0.2.28.jsonl`.

### Swift fine-tunes against their base models

The Swift models of UkisAI replace Inkling-2-Mini on radiance and DaisyRose on llama.cpp. Each pair
ran one after the other on 2026-12-03 afternoon, with 1.2 to 1.3 GiB of VRAM held by the desktop at
the start. Medians of 3 runs.

| Setup | Prefill, long prompt | Decode, long prompt | Decode, short prompts | Drafter acceptance | Context |
|---|---|---|---|---|---|
| radiance 2.4.1, Inkling-2-Mini IQ4R-V4, REL variant | 5,032 tok/s | 81.7 tok/s | 78 to 98 tok/s | | 131K |
| radiance 2.4.1, Swift Inkling 2 Mini IQ4R-V4, REL variant | 5,045 tok/s | 82.6 tok/s | 75 to 117 tok/s | | 131K |
| llama.cpp 12949, DaisyRose IQ3_XXS, MTP | 847 tok/s (TTFT 42.7 s) | 54.6 tok/s | 59 to 67 tok/s | 48 to 63% | 122,624 |
| llama.cpp 12949, Swift 1.5 27B IQ3_S + MTP head | 834 tok/s (TTFT 43.4 s) | 56.3 tok/s | 64 to 66 tok/s | 63 to 66% | 116,480 |

- The speeds of each pair are equal within the spread of the runs.
- The DFlash 2 drafter was trained on the base Inkling-2-Mini; it keeps its speed on Swift Inkling.
- Swift Inkling stopped before the 1,024-token cap on two short prompts (964 and 912 tokens). The
  other answers of both pairs reach the cap, so this benchmark does not show the shorter thinking
  that UkisAI reports.
- The MTP head of Swift 27B takes VRAM: `-fitt` gives it 6K fewer tokens of context than DaisyRose.
  UkisAI did not measure the quality of the head.
- Results: `20261203-101716-radiance-swiftinkling-iq4r-2.4.1.jsonl`,
  `20261203-100248-radiance-inkling-iq4r-rel2-2.4.1.jsonl`, `20261203-102529-llama-daisyrose-12949-b.jsonl`
  and `20261203-103233-llama-swift27b-iq3s-12949.jsonl`.
