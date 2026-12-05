---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
  - llama.cpp
  - gguf
  - looped-transformer
  - loop-neural-networks
---

# Prime-Inkling-2-Mini

Inkling 2 Mini with the fixed gates of [Loop Neural Networks for Parameter Sharing](https://arxiv.org/abs/2409.14199) (Ng and Wang, 2024). No training.

Inkling 2 Mini loops a block of shared weights and merges each pass through a gate controller that runs for every token. Prime-Inkling-2-Mini replaces that controller with fixed gate vectors, fit in closed form against the original model. All other weights are the original ones.

> **Update (6 Dec 2026): up to 40% less thinking, same accuracy.**
> The built-in chat template now runs every thinking effort level above 0.65 at 0.65. Weights and gates are identical to the first release. On the 130 held-out questions with thinking on, the model still answers 130/130 and uses 32% fewer thinking tokens than the first release (40% with the sampling settings stored in the file). In the greedy test below its mean thinking length is 650 tokens, against 649 for the original model and 955 for the first release. Nothing to change on your side: just download the file again.
>
> | You set | First release | Now |
> |---|---|---|
> | default, high (0.9) | 0.9 | 0.65 |
> | xhigh (0.99) | 0.99 | 0.65 |
> | medium (0.7) | 0.7 | 0.65 |
> | low (0.2), minimal (0.1), off | unchanged | unchanged |
>
> Medium currently runs at the same level as high; a per-level mapping will follow.

Dark green: Prime-Inkling-2-Mini ahead.

| | Inkling 2 Mini | Prime |
|---|---:|---:|
| Gate arithmetic per token (multiply-adds) | 56.6 M | \\(\color{#0b5d2a}\textsf{\textbf{0.44 M}}\\) |
| Gate weights | 108 MiB | \\(\color{#0b5d2a}\textsf{\textbf{1.69 MiB}}\\) |
| Decode speed, Apple M3 Max | 33.6 tok/s | \\(\color{#0b5d2a}\textsf{\textbf{37.8 tok/s}}\\) |
| Decode speed, RTX 3090 | 90.9 tok/s | \\(\color{#0b5d2a}\textsf{\textbf{95.3 tok/s}}\\) |
| Prefill speed, RTX 3090 | 2,471 tok/s | \\(\color{#0b5d2a}\textsf{\textbf{2,657 tok/s}}\\) |
| Held-out accuracy, thinking on (n = 130, greedy decoding, 2,000-token thinking limit) | 128 | \\(\color{#0b5d2a}\textsf{\textbf{130}}\\) |
| Held-out accuracy, thinking off (n = 486) | 258 | \\(\color{#0b5d2a}\textsf{\textbf{264}}\\) |
| WikiText-2 loss (nats per token) | 2.576 | 2.599 |

Method, full results and limitations: https://github.com/max-ng/prime-inkling-2-mini

## Files

| File | Quantisation | Size |
|---|---|---:|
| `Prime-Inkling-2-Mini-IQ4_NL.gguf` | IQ4_NL | 17.5 GB |

## Usage

This file needs a llama.cpp build with the fixed-gate change. Stock llama.cpp refuses it with a missing-tensor error until the change is merged upstream.

```sh
git clone -b prime-inkling https://github.com/max-ng/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON
cmake --build llama.cpp/build --config Release -j
llama.cpp/build/bin/llama-server -hf Max-ng/Prime-Inkling-2-Mini-GGUF
```

Drop `-DGGML_CUDA=ON` on a Mac.

## Licence and attribution

Inkling 2 Mini is released by Thinking Machines under Apache 2.0, with a [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) that also covers modified versions. This is a modified version: the per-token gate controllers are removed and replaced by fixed gate vectors. This project is not affiliated with or endorsed by Thinking Machines.

```bibtex
@article{ng2024loop,
  title   = {Loop Neural Networks for Parameter Sharing},
  author  = {Ng, Kei-Sing and Wang, Qingchen},
  journal = {arXiv preprint arXiv:2409.14199},
  year    = {2024}
}
```
