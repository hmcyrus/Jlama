# 12 · Mini-project — Build a working transformer in pure Java

> **Goal.** Implement every box from chapter 01 in one self-contained Java
> file. ~300 lines, no dependencies, no Jlama imports. Run it with the
> single-file source launcher (JEP 330).

After reading chapters 01–11 you have a mental model. The fastest way to
make it click is to write the thing. This mini-project is a minimal
**character-level** transformer LM with random (seeded) weights. It won't
say anything intelligent — the weights aren't trained — but the *machinery*
runs end-to-end: tokenize, embed, attention with RoPE and a KV cache,
SwiGLU FFN, RMSNorm, lm_head, sampling, decode loop.

When you understand what every line does, you can read Jlama's production
code without surprises. Every step here maps to a Jlama file (linked
inline below).

## What it does

```
$ java TinyTransformer.java
prompt: hello
generated: hello?xUq...
(continues for 20 chars)
```

The text is gibberish — the model has random weights — but each character
came out of a real forward pass through:

1. A toy byte-level "tokenizer" (each char is one token).
2. Embedding lookup.
3. 2 transformer blocks, each:
   - Pre-norm (RMSNorm)
   - Multi-head causal self-attention with RoPE and KV cache
   - Residual
   - Pre-norm
   - SwiGLU FFN
   - Residual
4. Final RMSNorm.
5. lm_head matmul.
6. Argmax sampling (deterministic since weights are seeded).
7. Append, repeat.

## Run it

You need Java 21+:

```bash
cd docs/learning/mini-project
java TinyTransformer.java
```

That's it. No build step. JEP 330 ("Launch single-file source code
programs") compiles and runs the file in one shot.

If you want to play:

```bash
java TinyTransformer.java "your prompt here" 40    # custom prompt, 40 new tokens
```

## Where every concept lives in the file

| Concept (chapter)            | Methods in `TinyTransformer.java`             | Production code in Jlama                                         |
|------------------------------|------------------------------------------------|------------------------------------------------------------------|
| Tokenizer (02)               | `encode`, `decode`                             | `safetensors/tokenizer/BPETokenizer.java`                        |
| Embedding lookup (03)        | `embed`                                        | `model/AbstractModel.java`                                       |
| Tensor (3)                   | plain `float[][]` and `float[]`                | `tensor/AbstractTensor.java`                                     |
| RMSNorm (04)                 | `rmsNorm`                                      | `model/RMSNorm.java`                                             |
| Q/K/V projections (05)       | inside `attention`                             | `model/CausalSelfAttention.java`                                 |
| RoPE (05)                    | `applyRope`                                    | `model/CausalSelfAttention.java` (lines 245, 252, 289)           |
| Scaled dot-product (05)      | inside `attention`                             | `model/CausalSelfAttention.java`                                 |
| Causal mask (05)             | `for (j <= t)` loop bound                      | `model/CausalSelfAttention.java`                                 |
| KV cache (05)                | `KVCache` class + `attention` reuse            | `tensor/KvBufferCache.java`                                      |
| Softmax (05/07)              | `softmax`                                      | various                                                          |
| SwiGLU FFN (06)              | `ffn`                                          | `model/MLPBlock.java`                                            |
| Final lm_head (01)           | `matVec(x, W_out)` at end of `forward`         | `model/AbstractModel.java`                                       |
| Argmax sampling (07)         | `argmax`                                       | `model/AbstractModel.java::sample`                               |
| Decode loop (01)             | `main`                                         | `model/AbstractModel.java::generate`                             |

## Exercises (optional)

Once it runs:

1. **Add temperature sampling.** Replace `argmax` with the probabilistic
   sampler from chapter 07. Set `temperature=0.0` and confirm it produces
   the same output as `argmax`.
2. **Print the per-token attention weights.** Modify `attention` to print
   the softmax matrix for a single head. With random weights it'll be
   ~uniform, which is itself a useful observation.
3. **Add a third block.** Confirm the output changes (more capacity, same
   random init).
4. **Implement GQA.** Reduce the number of K/V heads. The Q heads share
   K/V across groups. Verify shapes match.
5. **Add layer-wise int8 weights.** Quantize each weight matrix on
   construction to int8 + per-row scale, dequantize in the matmul. Confirm
   the output is *similar* but not identical.

Each of these brings you one chapter closer to the real Jlama code.

## What's intentionally missing

- Real tokenizer (we use one-byte-per-token).
- Real trained weights (ours are random).
- Multi-head fusion / SIMD (we use scalar loops).
- Multi-sequence / batched inference.
- Anything performance-sensitive.

This file is a **teaching aid**, not a starting point for a fast engine.
For the fast version, read `PanamaTensorOperations.java` and
`CausalSelfAttention.java`.

## The code

[`TinyTransformer.java`](TinyTransformer.java) — the whole thing in one
file. Open it next to chapter 04, 05, and 06 and read the corresponding
methods.

Next: [13-where-to-contribute.md](../13-where-to-contribute.md).
