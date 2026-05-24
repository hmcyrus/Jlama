# 01 · What "LLM inference" actually means

> **Goal of this chapter.** Be able to draw the full inference pipeline on a
> napkin and name every box.

## The 30-second version

A large language model is a function. You give it a sequence of tokens, it
gives you a probability distribution over what the *next* token should be.
"Inference" is the act of running that function — repeatedly — to produce
text.

```
   "The capital of France is"
            │
            ▼
    ┌───────────────┐
    │  tokenizer    │   text  ->  [int, int, int, ...]
    └───────────────┘
            │
            ▼
    ┌───────────────┐
    │   embedding   │   int -> vector (float[D])
    └───────────────┘
            │
            ▼
    ┌───────────────┐
    │  L transformer│   vectors -> vectors
    │     blocks    │   (this is the "thinking" part)
    └───────────────┘
            │
            ▼
    ┌───────────────┐
    │ final RMSNorm │
    └───────────────┘
            │
            ▼
    ┌───────────────┐
    │ "lm_head"     │   vector -> logits over vocab (float[V])
    │ (a matmul)    │
    └───────────────┘
            │
            ▼
    ┌───────────────┐
    │   sampler     │   logits -> one token id
    └───────────────┘
            │
            ▼
        " Paris"
```

That's the whole show. Everything else in this guide is "how does each box
work, and how does Jlama implement it efficiently in Java?"

## Training vs. inference

We do not cover training. Training is the process that *produces* the weights
of those boxes — it requires running the model forward, comparing the output
to a known correct answer, then walking gradients backward to nudge every
weight. It needs orders of magnitude more compute and a totally different
codebase.

Inference is the easy direction: weights are frozen `float` arrays loaded
from disk, and we just do the forward pass.

Jlama is an **inference-only** engine. There is no backward pass anywhere
in the code.

## Two phases of inference

When you actually run a model, the work splits into two phases that look
different and have different performance characteristics:

### 1. Prefill (a.k.a. "prompt processing")

You hand the model your full prompt at once. The model processes all `T_prompt`
tokens together. This is **compute-bound**: lots of big matmuls, hardware
loves it.

### 2. Decode (a.k.a. "token generation")

You generate one token at a time. For each step:
1. Feed the *one* new token through the model.
2. Reuse cached intermediate state from previous steps (the **KV cache** —
   chapter 05).
3. Sample one token from the output distribution.
4. Append it to the sequence. Go to 1.

This phase is **memory-bandwidth-bound**: each step touches every weight in
the model once, but does very little compute per weight. The bottleneck is
reading weights from RAM into the CPU, not the arithmetic itself. This is
*why* quantization (chapter 08) helps so much — smaller weights → fewer
bytes to move → faster decode.

## What does the model actually compute?

A transformer-based LLM is a stack of identical-shape blocks. A "block"
contains:

- An **attention** layer (lets each token look at previous tokens).
- A **feed-forward network (FFN)** (does per-token computation).
- Two **normalization** layers and two **residual** (skip) connections.

You stack 20–80 of these blocks. That's it. There are no recurrent
connections, no convolutions, no fancy gates. Just stacks of attention and
FFN with normalization glue.

What makes one model different from another:
- The size of `D` (model dimension), `H` (heads), `L` (layers), `V` (vocab).
- Which exact normalization (RMSNorm vs LayerNorm).
- Which exact FFN nonlinearity (SwiGLU vs GeLU).
- Whether attention is full, grouped-query, or multi-query.
- Whether the FFN is dense or a Mixture of Experts.
- The tokenizer's vocabulary.
- The values of the weights (this is the actual model).

The rest of the chapters fill in each of those boxes.

## Read the code

Open these and just skim — don't try to understand yet.

- `jlama-cli/src/main/java/com/github/tjake/jlama/cli/commands/ChatCommand.java`
  — top-level entry point for the `chat` CLI. The outer loop that calls into
  the model lives near the bottom.
- `jlama-core/src/main/java/com/github/tjake/jlama/model/AbstractModel.java`
  — the base class every model extends. `generate()` is the prefill+decode
  loop in plain Java.

You'll see method names like `forward`, `embed`, `transformerForward`,
`maybeQuantize`, `sample`. By the end of chapter 07 every one will make
sense.

## Check yourself

1. What's the difference between prefill and decode, and which is
   memory-bandwidth-bound?
2. Does an LLM produce one full sentence in a single forward pass, or
   one token per forward pass?
3. Name the seven boxes in the pipeline diagram.

Next: [02-tokenization.md](02-tokenization.md).
