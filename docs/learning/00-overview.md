# Learning Jlama: An LLM-Inference-in-Java Study Plan

> **Audience.** You know Java well. You do *not* know how LLM inference works.
> By the end of this plan you will be able to read Jlama's core code, explain
> what every step of a forward pass does, and pick up a starter contribution.

This is a self-contained track. Every chapter is a single markdown file you can
read top-to-bottom. Code pointers reference real files in this repo so you can
cross-check theory against Jlama's implementation.

## How to use this plan

Read in order. Each chapter is ~10–20 minutes. Most chapters end with two things:

1. **Read-the-code** — a short list of files/methods in Jlama that implement
   what the chapter just described.
2. **Check yourself** — 2–3 questions you should be able to answer.

At the end you build a **tiny end-to-end transformer in pure Java** (under 300
lines, single file, no Jlama dependency) so the mechanics stop being abstract.
Then we point you at "good first contribution" areas.

## Roadmap

| #  | Chapter                                                                                | Why it matters                                |
|----|-----------------------------------------------------------------------------------------|-----------------------------------------------|
| 01 | [What "LLM inference" actually means](01-what-is-llm-inference.md)                      | The whole pipeline in one picture             |
| 02 | [Tokenization: text ↔ ints](02-tokenization.md)                                          | Why "tokens" aren't words                     |
| 03 | [Tensors and embeddings](03-embeddings-and-tensors.md)                                   | Jlama's `AbstractTensor`, the workhorse       |
| 04 | [Inside a transformer block](04-transformer-block.md)                                    | The unit that gets stacked 20–80 times        |
| 05 | [Attention, KV cache, RoPE, GQA, paged attention](05-attention-deep-dive.md)             | The bit that took the field 30 years to land  |
| 06 | [Feed-forward, SwiGLU, Mixture of Experts](06-feedforward-and-moe.md)                    | Where most of the parameters live             |
| 07 | [Sampling: turning logits into text](07-sampling.md)                                     | Why the same prompt gives different answers   |
| 08 | [Quantization: why Q4 isn't witchcraft](08-quantization.md)                              | How a 7B model fits on a laptop               |
| 09 | [Why Java? The Panama Vector API and friends](09-performance-java.md)                    | The thing that makes Jlama competitive        |
| 10 | [SafeTensors and model loading](10-safetensors-and-loading.md)                           | How a `.safetensors` file becomes a model     |
| 11 | [Distributed inference: jlama-net](11-distributed-inference.md)                          | Splitting a model across machines             |
| 12 | [Mini-project: build a working transformer in 300 lines of Java](mini-project/README.md) | Make it click                                  |
| 13 | [Where to contribute next](13-where-to-contribute.md)                                    | Turn study into PRs                            |

## Prerequisites

- **Java 21+** installed. `java --version` should print ≥ 21.
- **Maven wrapper** works (`./mvnw -v` from repo root).
- A clone of this repo. That's it.

You do *not* need:

- Prior ML knowledge. We build it from scratch.
- A GPU. Jlama runs on CPU.
- Python. We never leave the JVM.

## A note on the math

The chapters use math when math is the clearest explanation, but every formula
is followed by either a Java snippet or a worked numeric example. If you can
read `for (int i = 0; i < n; i++) sum += a[i] * b[i];` you can read everything
in here.

## Conventions

- **`B`** = batch size, **`T`** = sequence length (tokens so far),
  **`D`** = model dimension (a.k.a. hidden size, embedding size),
  **`H`** = number of attention heads, **`Dh = D/H`** = per-head dim,
  **`V`** = vocab size, **`L`** = number of transformer layers.
- A tensor of "shape `[T, D]`" is a 2-D array, `T` rows of `D` floats.
- Code is illustrative Java unless the file says otherwise; performance
  shortcuts (SIMD, fused kernels, etc.) come in chapter 09.

Ready? Open [01-what-is-llm-inference.md](01-what-is-llm-inference.md).
