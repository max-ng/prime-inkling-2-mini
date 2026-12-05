# Prime-Inkling-2-Mini

*Inkling 2 Mini with the fixed gates of Loop Neural Networks (2024). No training.*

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

![Figure 1](assets/overview.svg)

**Figure 1.** (a) Loop Neural Networks (2024): a fixed start, a block of shared weights that is looped, a fixed gate with a residual sum, and a fixed end. (b) Inkling 2 Mini (2026) has the same outline; its gate is computed per token by a controller. (c) Prime-Inkling-2-Mini: Inkling 2 Mini after its gate controller is replaced by fixed gate vectors as in (a). Dark green marks where it is ahead, light green where the two are level.

## Summary

Loop Neural Networks have helped pioneer the use of learnable, iteration-specific residual gates in weight-sharing architectures for GPT-2-style autoregressive language modelling since 2024. Our work has since been cited by researchers affiliated with over 30 institutions and research groups, including Google DeepMind, Microsoft Research, Alibaba, Baidu, ByteDance, KAIST, Tsinghua University, and the Chinese Academy of Sciences.

Inkling 2 Mini loops a block of shared weights and merges each pass with the previous one through a gate controller that is evaluated for every token. We replace that controller with fixed per-channel gate vectors, the gate of [Loop Neural Networks for Parameter Sharing](https://arxiv.org/abs/2409.14199) (Ng and Wang, 2024). The vectors are obtained by one closed-form least-squares fit against the original model. All other weights are unchanged.

> [!IMPORTANT]
> No training, gradient step or LoRA is used. This is a first version and nothing has been optimised yet: the gate vectors, the remaining weights and the inference graph can all still be tuned.

## Results

![Figure 2](assets/frontier.svg)

**Figure 2.** Coding scores against theoretical decoding speed for open models under 100B parameters, redrawn from Figure 1 of the Inkling 2 Mini announcement [7]; all scores and speeds are as reported there. Prime-Inkling-2-Mini (open circle) is drawn beside Inkling 2 Mini: its decode speed is up to 12.5% higher in our measurements, and its score on these two benchmarks was not re-run.

![Figure 3](assets/results.svg)

**Figure 3.** Held-out accuracy with thinking on and off, open-ended requests, and language-model loss. Identical prompts, decoding settings and token budgets for both models. Thinking on: greedy decoding, 2,000-token thinking limit. Dark green: Prime-Inkling-2-Mini ahead; light green: level.

### Examples

**Left: Prime-Inkling-2-Mini, Inkling 2 Mini with the fixed gates of Loop Neural Networks. Right: Inkling 2 Mini, the original.** Thinking on, with the same prompt, settings and token budget on both sides. One run per request is shown; every run of both models is counted in the table below. The three.js scenes are shown as a time-lapse of about two minutes of their own camera motion; Prime-Inkling-2-Mini's pagoda scene has a fixed camera, so for the recording it was turned at the speed of the original's scene and moved back to show the whole tower. The full prompts and three.js scenes are in [`examples/`](examples/). The examples were generated with the first release's default thinking effort, 0.9.

<table>
<tr><th width="50%">Prime-Inkling-2-Mini (Loop Neural Networks)</th><th width="50%">Inkling 2 Mini (original)</th></tr>
<tr><td colspan="2"><b>Voxel pagoda garden</b> · three.js, sampled (temperature 0.7, top-p 0.95) · <i>“a pagoda in a beautiful garden with trees, including some cherry blossoms”</i></td></tr>
<tr><td><img src="assets/examples/pagoda-prime.gif" width="400" alt="Voxel pagoda garden, Prime-Inkling-2-Mini"></td><td><img src="assets/examples/pagoda-inkling.gif" width="400" alt="Voxel pagoda garden, Inkling 2 Mini"></td></tr>
<tr><td colspan="2"><b>Voxel lighthouse island</b> · three.js, written as a file over several tool-calling turns · <i>“a small floating voxel island at golden hour” with a lighthouse, houses, boats and seagulls</i></td></tr>
<tr><td><img src="assets/examples/lighthouse-prime.gif" width="400" alt="Voxel lighthouse island, Prime-Inkling-2-Mini"></td><td><img src="assets/examples/lighthouse-inkling.gif" width="400" alt="Voxel lighthouse island, Inkling 2 Mini"></td></tr>
<tr><td colspan="2"><b>Pelican on a bicycle</b> · SVG, greedy decoding · <i>“Generate an SVG of a pelican riding a bicycle.”</i></td></tr>
<tr><td><img src="assets/examples/pelican-prime.svg" width="400" alt="SVG: a pelican riding a bicycle, Prime-Inkling-2-Mini"></td><td><img src="assets/examples/pelican-inkling.svg" width="400" alt="SVG: a pelican riding a bicycle, Inkling 2 Mini"></td></tr>
<tr><td colspan="2"><b>Parrot on a branch</b> · SVG, sampled (temperature 0.7, top-p 0.95) · <i>“Generate an SVG of a parrot sitting on a branch.”</i></td></tr>
<tr><td><img src="assets/examples/parrot-prime.svg" width="400" alt="SVG: a parrot sitting on a branch, Prime-Inkling-2-Mini"></td><td><img src="assets/examples/parrot-inkling.svg" width="400" alt="SVG: a parrot sitting on a branch, Inkling 2 Mini"></td></tr>
</table>

<details open>
<summary>Numbers as text</summary>

Dark green: Prime-Inkling-2-Mini ahead; light green: level.

| Cost | Inkling 2 Mini | Prime | Change |
|---|---:|---:|---:|
| Gate arithmetic per token (multiply-adds) | 56.6 M | $\color{#0b5d2a}\textsf{\textbf{0.44 M}}$ | $\color{#0b5d2a}\textsf{\textbf{−99\%}}$ |
| Gate weights | 108 MiB | $\color{#0b5d2a}\textsf{\textbf{1.69 MiB}}$ | $\color{#0b5d2a}\textsf{\textbf{−98.4\%}}$ |
| Controller projections / tanh in the graph | 288 / 192 | $\color{#0b5d2a}\textsf{\textbf{0 / 0}}$ | $\color{#0b5d2a}\textsf{\textbf{removed}}$ |
| Decode speed, Apple M3 Max | 33.6 tok/s | $\color{#0b5d2a}\textsf{\textbf{37.8 tok/s}}$ | $\color{#0b5d2a}\textsf{\textbf{+12.5\%}}$ |
| Prefill speed, Apple M3 Max | 518 tok/s | $\color{#0b5d2a}\textsf{\textbf{536 tok/s}}$ | $\color{#0b5d2a}\textsf{\textbf{+3.5\%}}$ |
| Decode speed, RTX 3090 | 90.9 tok/s | $\color{#0b5d2a}\textsf{\textbf{95.3 tok/s}}$ | $\color{#0b5d2a}\textsf{\textbf{+4.9\%}}$ |
| Prefill speed, RTX 3090 | 2,471 tok/s | $\color{#0b5d2a}\textsf{\textbf{2,657 tok/s}}$ | $\color{#0b5d2a}\textsf{\textbf{+7.5\%}}$ |
| Peak VRAM, RTX 3090 | 17,963 MiB | $\color{#0b5d2a}\textsf{\textbf{17,855 MiB}}$ | $\color{#0b5d2a}\textsf{\textbf{−108 MiB}}$ |
| Model file | 17.63 GB | $\color{#0b5d2a}\textsf{\textbf{17.52 GB}}$ | $\color{#0b5d2a}\textsf{\textbf{−111 MB}}$ |

| Thinking on, n = 130 | HumanEval | Math | Retrieval | Total | Mean thinking tokens |
|---|---:|---:|---:|---:|---:|
| Inkling 2 Mini | 58/60 | 30/30 | 40/40 | 128/130 | 649 |
| Prime-Inkling-2-Mini | $\color{#0b5d2a}\textsf{\textbf{60/60}}$ | $\color{#4f9d69}\textsf{30/30}$ | $\color{#4f9d69}\textsf{40/40}$ | $\color{#0b5d2a}\textsf{\textbf{130/130}}$ | 955 |

<sub>Thinking on: greedy decoding, 2,000-token thinking limit.</sub>

<sub>These rows were measured with the first release's default thinking effort, 0.9.</sub>

| Thinking off, n = 486 | Retrieval | Math | Dialogue | Text | Code | HumanEval | GraphWalks | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Inkling 2 Mini | 20/100 | 1/60 | 40/40 | 6/60 | 60/60 | 126/140 | 5/26 | 258 |
| Prime-Inkling-2-Mini | $\color{#0b5d2a}\textsf{\textbf{28/100}}$ | $\color{#0b5d2a}\textsf{\textbf{4/60}}$ | 37/40 | $\color{#0b5d2a}\textsf{\textbf{8/60}}$ | $\color{#4f9d69}\textsf{60/60}$ | 122/140 | $\color{#4f9d69}\textsf{5/26}$ | $\color{#0b5d2a}\textsf{\textbf{264}}$ |

| Open-ended requests, thinking on | Inkling 2 Mini | Prime |
|---|---:|---:|
| Voxel pagoda, 1 greedy + 4 sampled runs completed | 5/5 | $\color{#4f9d69}\textsf{5/5}$ |
| Voxel lighthouse island, scene file written over several tool-calling turns | 1/1 | $\color{#4f9d69}\textsf{1/1}$ |
| SVG parrot, 1 greedy + 4 sampled runs completed | 5/5 | $\color{#4f9d69}\textsf{5/5}$ |
| SVG pelican, 1 greedy + 4 sampled runs completed | 5/5 | 4/5 |
| Tokens used for 11 everyday requests | 59,550 | $\color{#4f9d69}\textsf{60,125}$ |

| Language-model loss | Inkling 2 Mini | Prime | Change |
|---|---:|---:|---:|
| WikiText-2 (nats per token) | 2.576 | 2.599 | +0.023 |

</details>

## Method

At each of the 96 merge sites (2 looped passes × 12 looped layers × the Q, K, V and MoE inputs) Inkling 2 Mini computes

```
y = κ(x, m) · x + γ(x, m) · m
```

where `x` is the current pass, `m` is the message from the previous pass, and `κ`, `γ` are produced per token by a rank-64 controller with two `tanh` per site. We use

```
y = a · x + b · m
```

with `a` and `b` fixed vectors, one value per channel, separate for each pass, layer and site. The controller is not built and its weights are not loaded. The loop, the shared weights, the cross-pass attention that produces `m`, the residual connections, the MoE routing and the KV cache are unchanged.

The vectors are fit in two steps:

1. Run the original model on a calibration set and record `x`, `m` and the controller output `y` at every merge site.
2. For each site and channel, solve `min Σ (y − a·x − b·m)²` in closed form.

The calibration set is the original model's own output on two kinds of text: 250 generated questions answered with thinking off (100,000 token positions), and 76 requests answered with thinking on (121,421 token positions). Held-out questions and the open-ended evaluation requests were never used for fitting or for choosing between variants. HumanEval, GraphWalks BFS and WikiText-2 are public data; the other held-out categories are script-generated with fresh seeds.

## Background

[Loop Neural Networks for Parameter Sharing](https://arxiv.org/abs/2409.14199) (Kei-Sing Ng and Qingchen Wang, first posted 21 September 2024) loops the middle blocks of transformer layers with shared weights between a fixed start and a fixed end, and merges each loop through a fixed learned gate vector and a residual sum:

```
x(n) = x(n−1) + a_n ⊙ f_θ(x(n−1))
```

`a_n` is one learned vector per loop iteration, applied element-wise. On OpenWebText, an 81M-parameter GPT-2 with 6 layers looped 6 times reaches validation loss 3.11 against 3.12 for the 124M GPT-2, and a one-layer 45M model improves from 3.98 to 3.67 with two loops.

Inkling 2 Mini follows the same outline, with a gate that is computed per token. The experiment in this repository replaces that gate with the fixed per-pass vectors of the 2024 design.

![Figure 4](assets/timeline.svg)

**Figure 4.** Looped transformer work by date [1–7].

## Setup

One RTX 3090 (24 GB), `Inkling-2-Mini-IQ4_NL.gguf`, llama.cpp with full GPU offload, F16 KV cache and Flash Attention. Speeds are from `llama-bench -p 512 -n 128 -r 5` on the two model files, on the RTX 3090 (CUDA) and on an Apple M3 Max (Metal).

## Usage

Model file: [Max-ng/Prime-Inkling-2-Mini-GGUF](https://huggingface.co/Max-ng/Prime-Inkling-2-Mini-GGUF) on Hugging Face.

The model file needs a llama.cpp build with the fixed-gate change. Stock llama.cpp refuses the file with a missing-tensor error until the change is merged upstream.

```sh
git clone -b prime-inkling https://github.com/max-ng/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON
cmake --build llama.cpp/build --config Release -j
llama.cpp/build/bin/llama-server -hf Max-ng/Prime-Inkling-2-Mini-GGUF
```

Drop `-DGGML_CUDA=ON` on a Mac. The last command downloads the model on first use and serves an OpenAI-compatible API and a chat page on `http://localhost:8080`.

The change is small (about 130 lines, [`patches/llama.cpp-fixed-gates.patch`](patches/llama.cpp-fixed-gates.patch)). It only runs for a model file that carries fixed gate tensors; every other model, the original Inkling 2 Mini included, takes the unchanged code path. One optional part, enabled by `LLAMA_INKLING_GATE_STATS=1`, exposes the gate inputs and outputs of the original model for [refitting the gates](#refit-the-gates).

To reproduce the speed numbers:

```sh
llama.cpp/build/bin/llama-bench -m Inkling-2-Mini-IQ4_NL.gguf -m Prime-Inkling-2-Mini-IQ4_NL.gguf -ngl 99 -p 512 -n 128 -r 5
```

To build the model file yourself from the original weights:

```sh
pip install numpy gguf
python tools/embed_gates.py Inkling-2-Mini-IQ4_NL.gguf gates/prime-inkling-2-mini.npy Prime-Inkling-2-Mini-IQ4_NL.gguf
```

This keeps the original chat template; to get the capped thinking effort, pass `--jinja --chat-template-file chat-templates/capped.jinja` to `llama-server` (`chat-templates/original.jinja` restores the first-release behaviour).

### Refit the gates

The gates can be fit again on other text, for example on long reasoning, with the same closed-form fit and still no training. Three steps: run the original model on calibration text and sum the gate statistics, solve for the gate vectors, write the model file.

```sh
c++ -O3 -std=c++17 tools/gate_stats.cpp -Illama.cpp/include -Illama.cpp/ggml/include -Illama.cpp/vendor \
    -Lllama.cpp/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$PWD/llama.cpp/build/bin -o gate_stats
./gate_stats -m Inkling-2-Mini-IQ4_NL.gguf -i calibration.jsonl -o stats
python tools/fit_gates.py stats -o gates.npy
python tools/embed_gates.py Inkling-2-Mini-IQ4_NL.gguf gates.npy My-Prime-Inkling-2-Mini-IQ4_NL.gguf
```

`calibration.jsonl` has one request per line, `{"prompt": "...", "completion": "..."}`. The prompt is in the model's chat format (the `/apply-template` endpoint of `llama-server` returns it), and the completion is the original model's own reply, thinking included. Only completion tokens are counted. `fit_gates.py` adds several statistics files together, so a new set can be combined with an existing one.

The shipped gates come from 250 replies with thinking off (100,000 tokens) and 76 with thinking on (121,421 tokens), all written by the original model.

## Repository contents

| Path | Content |
|---|---|
| `gates/prime-inkling-2-mini.npy` | The fixed gate vectors, float32, shape (2 passes, 12 layers, 4 sites, 2, 2304 channels), 1.7 MiB |
| `tools/embed_gates.py` | Writes a GGUF with the fixed gates in place of the gate controllers |
| `tools/gate_stats.cpp` | Runs the original model on calibration text and sums the statistics for the fit |
| `tools/fit_gates.py` | Solves the fixed gate vectors from those statistics |
| `patches/llama.cpp-fixed-gates.patch` | The llama.cpp change: loader, graph and a fused CUDA kernel |
| `assets/` | Figures |
| `assets/examples/` | Recordings (GIF) and SVGs of the example outputs |
| `examples/` | The three.js scenes written by both models, and the prompts |

## Open work

This is a first version. Help is welcome on any of the points below: open an issue or a pull request.

- **Runtimes.** Only llama.cpp is supported so far, with a fused CUDA kernel for the fixed gate. On other backends, Apple Metal included, the gate runs as ordinary graph operations. Not done yet: a fused Metal kernel, merging the change into llama.cpp upstream, and ports to other runtimes such as MLX, vLLM, SGLang and Hugging Face Transformers.
- **Quantisations.** Only IQ4_NL has been built and tested.
- **Long reasoning.** No training was used, and the thinking sequences in the calibration set are short: generated with greedy decoding and capped at 1,200 to 2,500 tokens (about 1,600 on average). Treat benchmarks that need many thousands of thinking tokens with care. For those, the gate vectors can be refit on longer reasoning with the same closed-form fit ([Refit the gates](#refit-the-gates)), or tuned by gradient descent.
- **Thinking length.** No training was used yet, so the model may not have been adapted to end its thinking as early as the original. With thinking on and a generous token budget it can use more tokens; with thinking off the effect is small. The 6 Dec update caps the thinking effort at 0.65; levels at or below 0.65 are unchanged and can still think longer than the original at the same level. This can be closed by better alignment of the gate vectors or by training, and contributions are welcome.
- **Adaptation.** The model was trained with the per-token controller. The fixed gates replace that one part; the rest of the model is not adapted to them.
- **Inputs.** Image input and non-English text were not part of calibration or evaluation.
- **Long context.** GraphWalks BFS at 256K and MRCR were not run.

## Licence and attribution

Inkling 2 Mini is released by Thinking Machines under Apache 2.0, with a [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) that also covers modified versions. Prime-Inkling-2-Mini changes one part of that model: the per-token gate controllers are removed and replaced by fixed gate vectors. All other weights are the original ones. This project is not affiliated with or endorsed by Thinking Machines.

The code and the llama.cpp patch in this repository are released under Apache 2.0, see [LICENSE](LICENSE).

If you use this work, please cite:

```bibtex
@article{ng2024loop,
  title   = {Loop Neural Networks for Parameter Sharing},
  author  = {Ng, Kei-Sing and Wang, Qingchen},
  journal = {arXiv preprint arXiv:2409.14199},
  year    = {2024}
}
```

## References

1. Dehghani et al., *Universal Transformers*, 2018. [arXiv:1807.03819](https://arxiv.org/abs/1807.03819)
2. Giannou et al., *Looped Transformers as Programmable Computers*, 2023. [arXiv:2301.13196](https://arxiv.org/abs/2301.13196)
3. Yang et al., *Looped Transformers are Better at Learning Learning Algorithms*, 2023. [arXiv:2311.12424](https://arxiv.org/abs/2311.12424)
4. Ng and Wang, *Loop Neural Networks for Parameter Sharing*, 2024. [arXiv:2409.14199](https://arxiv.org/abs/2409.14199)
5. Fan et al., *Looped Transformers for Length Generalization*, 2024. [arXiv:2409.15647](https://arxiv.org/abs/2409.15647)
6. Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, 2025. [arXiv:2502.05171](https://arxiv.org/abs/2502.05171)
7. Thinking Machines, *Inkling 2 Mini*, 2026. [Release note](https://thinkingmachines.ai/news/inkling-2-mini/), [gate equations](https://www.goodfire.com/research/interpreting-inkling-2-mini/)
