# 08 · Quantization: why Q4 isn't witchcraft

> **Goal.** Understand block-wise int8/int4 quantization end-to-end —
> what's stored, how dequantization works, and why it's so cheap.

## The motivation

A weight matrix of 16M F32 values is 64 MB. Same matrix as int8 is 16 MB.
As int4 is 8 MB. Decode is memory-bound (chapter 01), so reading 4× less
memory ≈ ~4× faster decode, at the cost of small accuracy loss.

## Per-tensor quantization (the naive version)

Pick a single scale `s` so that all values fit into int8's range
`[-127, 127]`:

```
s = max(|w|) / 127
q[i] = round(w[i] / s)             // stored: int8
```

Dequantize on the fly during a matmul:

```
w[i] ≈ s * q[i]
```

Problem: a single outlier weight makes `s` huge, ruining precision for the
other 99.9% of weights. Real LLM weight tensors have very long-tailed
distributions, so per-tensor quantization tanks quality.

## Block-wise quantization (the actual approach)

Split the tensor into small **blocks** of B consecutive values (typically
B = 32 or 64). Each block gets its **own** scale.

```
for each block of B values:
    s_block = max(|w|) / 127
    q[i] = round(w[i] / s_block)
```

Now outliers only affect their own block. Quality recovers dramatically.
Memory overhead: one F16 or F32 scale per block. With B=32 and F16 scales,
overhead is `16 / (32*8) = 6.25%`.

The total stored size of a "Q8" tensor is approximately:

```
bytes = N * 1   (int8 weights)
      + (N/B) * 2   (F16 scales)
      ≈ 1.06 * N
```

For a 7B param model, ~7.4 GB instead of 14 GB (F16) or 28 GB (F32).

### Q4: nibble-packed int4

Same idea but values quantize to `[-7, 7]` (4 bits). Two values pack into
one byte. Storage:

```
bytes = N/2 + (N/B)*2 ≈ 0.56 * N
```

7B → ~3.9 GB. Quality drop is bigger than Q8 but typically <2 perplexity
points on common benchmarks. For chat, you mostly can't tell.

Quantization schemes vary in details (symmetric vs asymmetric, group size,
whether to store min as well as scale). The Jlama tensor classes encode
one specific scheme each (`Q4ByteBufferTensor`, `Q8ByteBufferTensor`).

## Dequantization during matmul

The whole reason quantization helps decode latency is that we **don't**
dequantize to a full F32 tensor in memory. We dequantize **inside the
matmul loop**, one block at a time, into registers:

```java
// Pseudocode for vec-by-quantized-mat dot product
float dot = 0;
for (int b = 0; b < numBlocks; b++) {
    float scale = scales[b];
    for (int i = 0; i < BLOCK; i++) {
        int q = packedWeights[b * BLOCK + i];   // int8 or unpacked int4
        dot += vec[b * BLOCK + i] * (q * scale);
    }
}
```

The trick: both the activation vec and the quantized weight block fit in
L1 cache, the per-block scale is reused B times, and modern CPUs SIMD-fuse
the int→float conversion. Net result: a Q4 matmul is roughly memory-bound
at the *bandwidth of int4 storage*, which is ~3.5× faster than F16.

## Why activations stay in F32

You may notice Jlama keeps activations in F32 (chapter 03). Why not
quantize activations too?

- Activations are *small* compared to weights. Per-layer activation is
  `T*D` floats; per-layer weights are ~`4*D*D + 3*D*intermediate`. For
  Llama-7B at T=2048: ~33 MB activations vs ~200 MB weights. Saving
  bandwidth here barely matters during decode where T=1 per step anyway.
- Activations have outliers per layer that hurt quantization quality.
- Keeping activations in F32 simplifies kernels.

There *are* schemes that quantize activations too (W8A8, W4A4), used at
production serving scale. Jlama doesn't ship those.

## What gets quantized, what doesn't

Typical practice:

| Tensor             | Quantized? | Why                                    |
|--------------------|------------|----------------------------------------|
| Q/K/V/O projections| yes        | Big, weight-dominant                   |
| FFN W1, W2, W3     | yes        | Biggest tensors in the model           |
| Embedding `E`      | sometimes  | Big, but used very sparsely per step   |
| lm_head            | sometimes  | Same as embedding (often tied)         |
| RMSNorm gains      | no         | Tiny, sensitivity to error             |
| Bias vectors       | no         | Tiny                                   |

Hugging Face repos often ship pre-quantized variants. Jlama can also
quantize on the fly when loading a F32/F16 model.

## Calibration vs. naive (post-training) quantization

The scheme described above is **post-training quantization (PTQ)**: take
the trained weights, compute scales, done. Works fine for Q8 and decent
for Q4 in most cases.

For very aggressive quantization (Q3, Q2) people use **calibration**: run
a small dataset through the model, observe activation statistics, choose
scales that minimize a per-layer reconstruction error. GPTQ and AWQ are
two popular calibration algorithms. They're loaders' concerns — at
inference time they all look like "block-wise scaled int4 weights."

## Read the code

- `jlama-core/src/main/java/com/github/tjake/jlama/tensor/Q8ByteBufferTensor.java`
  (lines 1–223) — Q8 layout. Note the per-block `factors` field.
- `jlama-core/src/main/java/com/github/tjake/jlama/tensor/Q4ByteBufferTensor.java`
  (lines 34–259) — Q4 layout with nibble packing.
- `jlama-core/src/main/java/com/github/tjake/jlama/tensor/operations/PanamaTensorOperations.java`
  (lines 33–2821) — where quantized matmul kernels live. Search for `q8`
  and `q4` method names; you'll see how blocks are streamed through SIMD
  registers.

## Check yourself

1. Why does per-tensor quantization fail and per-block quantization succeed?
2. Roughly what's the on-disk size of a 7B parameter model in Q4?
3. Why does Jlama dequantize inside the matmul rather than to a temporary
   F32 tensor?

Next: [09-performance-java.md](09-performance-java.md).
