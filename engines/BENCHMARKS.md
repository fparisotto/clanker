# Engine benchmarks

Measured on 2026-11-24, 2026-11-25 and 2026-11-29: RX 9070 XT 16 GB (gfx1201), Ryzen 9 9950X,
64 GB RAM, with the display on the RX 9070 XT. The Strata rows are image 0.2.21, except the Swift
row of the summary, which is 0.2.22. The raw results are in `~/.local/state/clanker-bench/*.jsonl`. No
amdgpu reset or fault in the kernel log during any run.

## Summary of the engines (display on the dGPU)

RX 9070 XT 16 GB, Ryzen 9 9950X, 64 GB RAM. Prefill on the long prompt; decode as the median of
1,024-token answers. The sections below have the method and the details.

| Engine | Model | Quant (size) | Prefill, long prompt | Decode, long prompt | Decode, short prompts | Context | Notes |
|---|---|---|---|---|---|---|---|
| Strata, ROCm | Swift 1.5 (Qwen3.8-Flash-Next fine-tune, MoE) | IQ3_XXS (76 GB) | 3,677 tok/s | 85 tok/s | 89 to 102 tok/s | 131K | `serve-strata-swift`, Strata 0.2.22; experts in RAM, 15 CPU workers |
| Strata, ROCm | Qwen3.8-Flash-Next | IQ3_XXS (76 GB) | 3,121 tok/s | 87 tok/s | 90 to 104 tok/s | 131K | no recipe |
| radiance, ROCm | Qwen3.8-27B, dense | IQ3R-S-V4 (13.2 GB) | 2,884 tok/s (1) | 77 tok/s (1) | 79 to 109 tok/s (1) | 38K | `serve-radiance-qwen`; DFlash2 drafter |
| radiance, ROCm | Qwen3.8-27B, dense | IQ3R-S-V4 | 2,885 tok/s (1) | 45 to 49 tok/s (1) | 49 tok/s (1) | 96K | drafter off |
| Strata, ROCm | Inkling-2-Mini | SQ-10 (10.5 GB) | 1,715 tok/s | 57 tok/s | 76 tok/s | 131K | recipe removed; every expert in VRAM |
| Maya, ROCm | Inkling-2-Mini | UD-Q4_K_XL (17.6 GB) | 732 tok/s | 57 tok/s | 58 to 74 tok/s | 131K | `serve-maya-inkling`; 8.6 GB of experts in VRAM, 6.1 GB pinned in RAM |
| Strata, ROCm | Inkling-2-Mini | SQ-15 (14.35 GB) | 336 tok/s | 34 tok/s | 53 to 58 tok/s | 131K | `vram-experts-gb=10`, the rest in RAM; recipe removed: retest with the display on the iGPU |
| Strata, ROCm | Inkling-2-Mini | UD-IQ3_XXS (11.7 GB) | 907 tok/s | 31 tok/s | 48 to 50 tok/s | 131K | `vram-experts-gb=9.7` |
| Strata, ROCm | Inkling-2-Mini | UD-Q4_K_XL (17.6 GB) | 483 tok/s | 22 tok/s | 27 to 32 tok/s | 131K | `vram-experts-gb=9.5`; Strata's plan: 447 / 15 / 17 to 18 |
| llama.cpp, Vulkan | Inkling-2-Mini | UD-IQ3_XXS (11.7 GB) | 253 tok/s | 37 tok/s | not measured | 131K | recipe removed: the other Inkling setups beat it |
| llama.cpp, Vulkan | Inkling-2-Mini | UD-Q4_K_XL (17.6 GB) | 263 tok/s | 19 tok/s | 19 to 21 tok/s | 131K | experts of 8 layers on the CPU |
| llama.cpp, Vulkan | Ternary Bonsai 2.5 27B (Qwen3.8-27B, ternary), dense | Q2_0 + MTP head (7.9 GB) | 1,030 tok/s | 65 tok/s | 75 to 86 tok/s | 131K | `serve-llama-bonsai`; all on the GPU, 14.2 GB of VRAM in use |
| llama.cpp, Vulkan | DaisyRose 27B, dense | IQ3_XXS (12.2 GB) | 804 tok/s | 48 tok/s | 57 to 69 tok/s | 128.5K | `serve-llama-daisyrose`; MTP drafter |
| llama.cpp, Vulkan, Nix build 12359 | DaisyRose 27B, dense | IQ3_XXS | 790 tok/s | 49 tok/s | 55 to 61 tok/s | 119K | |
| llama.cpp, ROCm | DaisyRose 27B, dense | IQ3_XXS | 999 tok/s | 38 tok/s | 48 to 57 tok/s | 107K | `-fitt 2048` |

(1) Another benchmark script, with a 32.5K-token prompt. The other rows: `bench/` (its README has
the prompts and formulas), long prompt 36.2K tokens (41.9K with the Inkling tokenizer).

## Quality of the models and quants

Published numbers, collected on 2026-11-25. Each project measures on its own texts, context and
reference, so compare a KL value only with another of the same model and source.

Model level, full precision:

| Model | AA Intelligence Index | DeepSWE 1.1 | SWE-bench Pro | LiveCodeBench v6 | Source |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | 29 (one source) | 58.7 | 62.5 | 91.9 | Qwen model card |
| Swift 1.5 | - | - | - | - | UkisAI: "accuracy loss <1% vs base", 63.4% fewer thinking tokens |
| Qwen3.8-27B | 20 (xhigh), 17 (medium) | 42.2 | 61.7 | 90.3 | Qwen model card |
| DaisyRose 27B (Qwen3.8-27B + RL) | - | 46.2 | - | - | RadixArk's own runs |
| Ternary Bonsai 2.5 27B | - | 27.0 (FP16 base: 30.1) | - | - | PrismML's own runs; its DeepSWE setup scores the base lower than Qwen's card |
| Inkling-2-Mini | 20.1 | 48.2 | - | - | Thinking Machines; the index through write-ups of Artificial Analysis |

Quant level, distance to the full model:

| Setup | Quant | Fidelity | Reference |
|---|---|---|---|
| strata, Flash-Next | ISTA IQ3_XXS | 99.4% of the BF16 task average (AIME25 100.0 = BF16, GPQA-D 91.4 against 91.9, LCB v6 86.3 against 87.4); Strata's next-token test: 84.5% same top token as Q8_0, KL 0.202 | ISTA-DASLab, against BF16 |
| strata, Swift 1.5 | IQ3_XXS | KLD 0.119 code, 0.116 prose | UkisAI, against Swift BF16, 512-token context |
| radiance, Qwen3.8-27B | IQ3R-S-V4 | KL 0.022, 94.8% same top token | radiance leaderboard, against BF16 |
| llama.cpp, Bonsai 2.5 | ternary, 1.76 bits a weight (Q2_0 slot) | SWE-bench Verified 75.6 (FP16 80.6, GSQ-RCO IQ3_XXS 73.2); tool calling 77.2 (FP16 77.7); 16 general benchmarks 82.1 (FP16 84.3, IQ3_XXS 81.7) | PrismML, against Qwen3.8-27B FP16 |
| llama.cpp, DaisyRose | bartowski IQ3_XXS | not published (Q3_K_M 0.057, IQ2_XXS 0.28 KLD) | bartowski |
| Maya, Inkling | UD-Q4_K_XL | 98.0% same top token, KLD 0.011 | Unsloth, against UD-Q8_K_XL |
| strata or llama.cpp, Inkling | UD-IQ3_XXS | 94.7%, KLD 0.027 | Unsloth, against UD-Q8_K_XL |
| strata, Inkling | SQ-10 | 92.4% same word, KL 0.050; WikiText-2 perplexity 6.46 against 6.14 | Strata, against the original model |
| strata, Inkling | SQ-15 (needs the display on the iGPU to fit) | 96.7%, KL 0.009 | Strata, against the original model |

- Flash-Next and its Swift fine-tune are the strongest models here; the IQ3_XXS quant keeps about 99%
  of the benchmark scores although its next-token agreement is low.
- Inkling-2-Mini, Qwen3.8-27B, DaisyRose and Bonsai 2.5 are about one level below, close to each
  other; Inkling and DaisyRose lead on agentic coding. Bonsai 2.5 is a compressed Qwen3.8-27B that
  PrismML measures above a 3-bit quant of it, at 1.76 bits a weight.

## Speed reference (display on the dGPU)

Medians of 3 runs, 1,024 generated tokens:

| Setup | Prefill, 32.5K-token prompt | Decode |
|---|---|---|
| llama.cpp, MTP on | 814 tok/s (TTFT 39.9 s) | 49 to 60 tok/s |
| radiance, drafter on, chunk 2048 | 2,884 tok/s (TTFT 11.3 s) | 77 to 109 tok/s |
| radiance, drafter on, chunk 1024 | 2,781 tok/s | 73 to 115 tok/s |
| radiance, drafter on, chunk 512 | 2,567 tok/s | 77 to 133 tok/s |
| radiance, drafter off, chunk 2048 | 2,885 tok/s | 45 to 49 tok/s |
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

### Strata 0.2.21 against 0.2.22

Swift 1.5 IQ3_XXS, `serve-strata-swift`, the same settings and prompts. Medians of 3 runs, decode in
tok/s, MTP acceptance as accepted / drafted tokens over the 3 runs:

| Prompt | Decode 0.2.21 | Decode 0.2.22 | MTP acceptance 0.2.21 | MTP acceptance 0.2.22 |
|---|---|---|---|---|
| `big` (prefill 3,078 against 3,677 tok/s) | 89.3 | 84.9 | 76.7% | 71.6% |
| `write-fn` | 101.0 | 95.5 | 78.6% | 73.3% |
| `explain` | 91.8 | 88.8 | 73.4% | 67.6% |
| `refactor` | 100.1 | 102.0 | 78.6% | 74.9% |

- Prefill on the long prompt is 19% faster (TTFT 11.75 s against 9.84 s).
- Decode is 3 to 5% slower on three prompts. `bench.py` sends no sampling parameters: 0.2.21 picks
  greedy for such a request when MTP is on, 0.2.22 uses the sampling of the model card (Strata
  #7070). Sampled text gives the drafter about 5 points less acceptance, which explains the decode
  difference. The 0.2.22 decode numbers are the speed with the model's own sampling.
- Results: `20261124-184904-strata-swift.jsonl` and `20261129-165207-strata-swift-0.2.22.jsonl`.
  Start to `/health`: 99 s. No amdgpu reset or fault in the kernel log.

### llama.cpp: system build against the container

DaisyRose IQ3_XXS, the same flags (`serve-llama-daisyrose`), the same script and prompts as the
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
`serve-llama-daisyrose` uses `server-vulkan`, for the decode speed and the context.

### Swift 1.5 against Flash-Next: tokens written

The same 7 prompts, 2 runs each, no low output cap (`20261124-185252-verbosity.jsonl`). Swift wrote
5,907 tokens in 65.7 s, Flash-Next 9,576 tokens in 113.3 s (sums of medians). The difference is in
the thinking on the 3 coding prompts (40 to 60% less); on explanation, math, logic and a one-word
answer the two are equal. Both gave the correct answer to the math, logic and one-word prompts.

### Inkling-2-Mini

Same script and prompts; the long prompt has 41.9K tokens with the Inkling tokenizer. Context 131K,
no drafter. Medians of 3 runs (llama.cpp: 1 run).

| Setup | Prefill, long prompt | Decode, long prompt | Decode, short prompts |
|---|---|---|---|
| strata, SQ-10 (10.5 GB), `vram-experts-gb=8.1` | 1,715 tok/s (TTFT 24.4 s) | 57 tok/s | 76 tok/s |
| Maya, UD-Q4_K_XL (17.6 GB), offload path: 8.6 GB of experts in VRAM, 6.1 GB pinned in RAM | 732 tok/s (TTFT 57.3 s) | 57 tok/s | 58 to 74 tok/s |
| strata, SQ-15 (14.35 GB), `vram-experts-gb=10 ram-experts-gb=2` | 336 tok/s (TTFT 124.7 s) | 34 tok/s | 53 to 58 tok/s |
| strata, UD-IQ3_XXS (11.7 GB), `vram-experts-gb=9.7` | 907 tok/s (TTFT 46.2 s) | 31 tok/s | 48 to 50 tok/s |
| strata, UD-Q4_K_XL (17.6 GB), `vram-experts-gb=9.5 ram-experts-gb=5.5` | 483 tok/s | 22 tok/s | 27 to 32 tok/s |
| strata, UD-Q4_K_XL, Strata's plan (`--vram-experts-gb 4.80 --ram-experts-gb 9.78`) | 447 tok/s | 15 tok/s | 17 to 18 tok/s |
| llama.cpp Vulkan, UD-IQ3_XXS, every layer on the GPU | 253 tok/s (TTFT 165.8 s) | 37 tok/s | not measured |
| llama.cpp Vulkan, UD-Q4_K_XL, experts of layers 4, 5, 18 to 23 on the CPU | 263 tok/s | 19 tok/s | 19 to 21 tok/s |

- Maya's offload path copies a missing expert from pinned RAM on the GPU; Strata computes it on the
  CPU, which costs most in prefill (SQ-15 and UD-Q4_K_XL with experts in RAM).
- Strata's own format is the fastest: its native kernels read SQ-10 directly. A GGUF is transcoded at
  load, and some UD-IQ3_XXS experts (1.19 GiB) stayed in RAM.
- Strata's plan for Inkling puts most experts in RAM on this card. Set `vram-experts-gb` to the size
  of the experts in GiB (SQ-10: 8.60 GB, so 8.1).
- llama.cpp builds the relative-position bias of Inkling as a dense mask, which disables the fast
  flash-attention kernel: prefill stays near 250 tok/s. Community reports for stock builds on AMD
  cards are 15 to 41 tok/s decode.
- Unsloth's mainline DSpark drafter does not load in llama.cpp build 12679 (`joint_proj` 5120x768
  against 2816x768), and Strata cannot read it either.
- No amdgpu reset or fault in the kernel log during the runs.
