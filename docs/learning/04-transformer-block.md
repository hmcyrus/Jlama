# 04 · Inside a transformer block

> **Goal.** Understand the unit that gets stacked `L` times. We name every
> piece here; chapter 05 zooms into attention and chapter 06 zooms into the FFN.

## The block, in pseudocode

```java
// Input:  x of shape [T, D]  (T tokens, each a D-vector)
// Output: y of shape [T, D]  (same shape — that's why blocks stack)

float[][] block(float[][] x, KvCache cache, int layerIdx) {
    // --- Sub-block 1: attention ---
    float[][] xn  = rmsNorm(x, attnNormWeights);
    float[][] att = selfAttention(xn, cache, layerIdx);
    float[][] h   = add(x, att);                 // residual

    // --- Sub-block 2: feed-forward ---
    float[][] hn  = rmsNorm(h, ffnNormWeights);
    float[][] ff  = feedForward(hn);
    float[][] y   = add(h, ff);                  // residual

    return y;
}
```

Three things to notice:

1. **Shape is preserved.** `D` in, `D` out. That's why you can stack blocks
   without writing adapter code between them.
2. **Norm comes *before* the sub-layer.** This is called "pre-norm" and is
   what every modern LLM uses (older transformers used "post-norm" and were
   harder to train).
3. **Residual connections.** Each sub-layer's output is *added* to its
   input. Without residuals, gradients vanish in deep stacks. (Inference
   doesn't care about gradients, but the residual is still there because the
   model was trained with it and the weights encode that assumption.)

The full model is then:

```java
float[][] forwardAll(int[] tokens) {
    float[][] x = embed(tokens);            // [T, D]
    for (int l = 0; l < L; l++) {
        x = block(x, cache, l);             // weights are per-layer
    }
    x = rmsNorm(x, finalNormWeights);
    float[][] logits = matmul(x, lmHead.T); // [T, V]
    return logits;
}
```

Then for *generation*, you take the last row of `logits` (shape `[V]`),
sample one id from it, append, and run again. That's the whole loop.

## RMSNorm: the simplest possible normalization

Layer normalization centers and rescales each vector so optimization
behaves. **RMSNorm** is a simplified version that skips the centering and
just rescales by the root-mean-square. It works as well as LayerNorm on
LLMs and is faster.

```java
float[] rmsNorm(float[] x, float[] gain) {
    float meanSq = 0f;
    for (float v : x) meanSq += v * v;
    meanSq /= x.length;
    float invRms = 1f / (float) Math.sqrt(meanSq + 1e-6f);
    float[] out = new float[x.length];
    for (int i = 0; i < x.length; i++) {
        out[i] = x[i] * invRms * gain[i];
    }
    return out;
}
```

That's the whole layer. Weights: one `float[D]` vector of per-channel gain.
No bias.

## Putting it on a diagram

```
          x (input, shape [T,D])
          │
          ├──────────────────────┐         (skip)
          ▼                      │
       RMSNorm (γ₁)              │
          │                      │
          ▼                      │
     self-attention              │
       (Q/K/V proj,              │
        score, softmax,          │
        weighted V,              │
        out proj)                │
          │                      │
          ▼                      │
          + ◄────────────────────┘
          │
          ├──────────────────────┐         (skip)
          ▼                      │
       RMSNorm (γ₂)              │
          │                      │
          ▼                      │
        FFN                      │
       (W1, SiLU, W2,            │
        gated variant: SwiGLU)   │
          │                      │
          ▼                      │
          + ◄────────────────────┘
          │
          ▼
          y (output, shape [T,D])
```

That diagram is the entire architectural innovation of the transformer.
Everything in this guide that comes after is just "what exactly happens
inside the attention box" and "what exactly happens inside the FFN box."

## Why does it work?

Hand-wavy intuition (you don't need this to read the code, but it helps):

- **Attention** lets each token look at all previous tokens and pull
  information out of them. The token "it" can attend to the noun it refers
  to and copy its features. The token "Paris" can attend to "capital of
  France" and notice it's likely the right completion.
- **FFN** takes each token's vector and applies a non-linear function. This
  is where "facts" live: an FFN can map the vector for "Paris" to a vector
  that has high cosine similarity to "France" or "Eiffel Tower." It's the
  feature-extractor/memorizer half of the layer.
- **Norm + residual** keep activations on a stable scale and let the
  network learn small refinements per layer.

## Weights per block

A single transformer block (D=4096, H=32, intermediate=11008, like Llama-7B)
has roughly:

| Tensor                      | Shape          | Params      |
|-----------------------------|----------------|-------------|
| attn `q_proj.weight`        | [D, D]         | 16.8 M      |
| attn `k_proj.weight`        | [D, D] (or GQA)| 16.8 M (or less) |
| attn `v_proj.weight`        | [D, D] (or GQA)| 16.8 M       |
| attn `o_proj.weight`        | [D, D]         | 16.8 M      |
| ffn  `gate_proj.weight`     | [interm, D]    | 45.0 M      |
| ffn  `up_proj.weight`       | [interm, D]    | 45.0 M      |
| ffn  `down_proj.weight`     | [D, interm]    | 45.0 M      |
| attn_norm gain              | [D]            | 4 k         |
| ffn_norm  gain              | [D]            | 4 k         |
| **block total**             |                | ~200 M      |

Times 32 layers = ~6.4 B. Plus embeddings and lm_head, you get the famous
~7 B parameter count. Pull out one block, you'd recognize it. Pull out
another, identical shape, different numbers.

## Read the code

- `jlama-core/src/main/java/com/github/tjake/jlama/model/TransformerBlock.java`
  (lines 30–224) — the block. `forward()` is the main method. Trace
  `pre-norm → attention → residual → pre-norm → ffn → residual`.
- `jlama-core/src/main/java/com/github/tjake/jlama/model/RMSNorm.java`
  (lines 21–57) — RMSNorm. `forward()` at line 34.
- `jlama-core/src/main/java/com/github/tjake/jlama/model/LayerNorm.java` —
  the LayerNorm base class (BERT etc.).
- `jlama-core/src/main/java/com/github/tjake/jlama/model/llama/LlamaModel.java`
  (lines 35–185) — how a concrete Llama model wires up the blocks.

## Check yourself

1. Why is the shape of a block's output the same as its input?
2. What does the residual connection do during inference? (Hint:
   nothing magical — it's literally `x + sublayer(rmsNorm(x))`.)
3. Why do modern LLMs use pre-norm instead of post-norm? (Wave your hands;
   the real answer is "they train better.")

Next: [05-attention-deep-dive.md](05-attention-deep-dive.md).
