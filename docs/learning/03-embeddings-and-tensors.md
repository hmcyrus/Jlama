# 03 · Tensors and embeddings

> **Goal.** Understand what a tensor is, what an embedding lookup does, and
> how Jlama represents tensors in Java.

## A tensor is a typed multi-dimensional array

A 1-D tensor is a vector: `float[D]`.
A 2-D tensor is a matrix: `float[R][C]` (but stored contiguously as
`float[R*C]` for cache locality).
A 3-D tensor: `float[A][B][C]` stored as `float[A*B*C]`. And so on.

In inference code, you'll rarely see anything above 4-D. Most operations
are matrix × matrix (a matmul) or matrix × vector (a "GEMV").

### Why a class, not just `float[]`?

Three reasons.

1. **Dtype.** A tensor's elements might be `float32`, `float16`, `bfloat16`,
   `int8` (quantized), or 4-bit-packed-into-bytes (`Q4`). The arithmetic
   differs per dtype.
2. **Layout.** Same logical shape `[R, C]` can be stored row-major or
   column-major. Quantized tensors also store a `scale` per block.
3. **Memory provenance.** A tensor may live on the Java heap, in a `MemorySegment`
   from `MemorySegment.ofShared(...)`, or memory-mapped from a file. Lifecycle
   and aliasing must be handled.

So tensor libraries (in any language) wrap the raw bytes in a class that
knows shape + dtype + layout + storage. Jlama's is called `AbstractTensor`.

### What you can do with a tensor in Jlama

The interesting methods, roughly:

```text
get(int... indices)             // read one element
set(float v, int... indices)    // write one element
slice(int dim, int index)       // a view, no copy
copy()                          // a new tensor with same contents
dotProduct(other, offset, len)  // sum_i this[i] * other[i]
mmul(other, out)                // matrix multiply
scale(factor)                   // in-place * factor
add(other)                      // in-place +
```

Plus the quantized subclasses add `getFactor()` to recover a real-value
scale (chapter 08).

You almost never instantiate `AbstractTensor` directly; you use a static
factory or load one from a SafeTensors file.

## Embeddings: the lookup table

The model's first learned object is the **embedding matrix**:

```
E : float[V, D]      // V = vocab size, D = model dimension
```

For each token id `i`, the embedding of that token is `E[i]`, a `float[D]`
vector. That's the entire "embedding layer." It's a *lookup*, not a matrix
multiply. (Mathematically it's equivalent to multiplying a one-hot vector by
`E`, but no one ever does it that way.)

```java
float[] embed(int tokenId) {
    return E.slice(0, tokenId).toFloatArray();  // pseudocode
}
```

For a prompt of `T` tokens, you do this `T` times and end up with a
`[T, D]` tensor. That's the input to the first transformer block.

### Tied weights

Many models save memory by **tying** the embedding matrix with the output
projection (the "lm_head") — using the *same* matrix `E` to map both
`id -> vector` (input) and `vector -> logits` (output). Llama unties them;
GPT-2 ties them. You'll see this as a boolean flag in the config.

## Numeric example

`V = 4`, `D = 3`. Embedding matrix:

```
E = [[0.1, 0.2, 0.3],     // id 0
     [0.4, 0.0, 0.0],     // id 1
     [0.0, 1.0, 0.0],     // id 2
     [-0.5, 0.5, 0.5]]    // id 3
```

Prompt = `[2, 0, 3]`. After embedding:

```
X = [[0.0, 1.0, 0.0],
     [0.1, 0.2, 0.3],
     [-0.5, 0.5, 0.5]]
```

`X` has shape `[T=3, D=3]`. Each row is a token; each row will get
transformed by the L blocks and eventually become a logit vector.

## Dtypes in inference

| dtype  | bytes/elem | range/precision           | used for                       |
|--------|------------|---------------------------|--------------------------------|
| F32    | 4          | ~7 decimal digits         | activations, math, debugging   |
| F16    | 2          | ~3 digits, ±65 504         | weights, sometimes activations |
| BF16   | 2          | F32 range, ~3 digits       | weights, activations on TPU/GPU|
| Q8     | 1 + scale  | int8, scaled per block     | quantized weights              |
| Q4     | 0.5 + scale| int4, scaled per block     | quantized weights              |

For a 7B-parameter model:
- F32 weights = 28 GB
- F16 = 14 GB
- Q8 = ~7.5 GB
- Q4 = ~4 GB

That's why quantization is a big deal. Chapter 08 covers the details.

In Jlama, the **activations** (the per-token vectors flowing through the
network) are usually F32 even when weights are quantized — the quantized
weight is dequantized on the fly during the matmul, and the result lands in
an F32 activation tensor.

## Read the code

- `jlama-core/src/main/java/com/github/tjake/jlama/tensor/AbstractTensor.java`
  — the base class. Skim the method signatures.
- `jlama-core/src/main/java/com/github/tjake/jlama/tensor/FloatBufferTensor.java`
  (or similar `*BufferTensor.java`) — a concrete F32 tensor.
- `jlama-core/src/main/java/com/github/tjake/jlama/tensor/Q8ByteBufferTensor.java`
  and `Q4ByteBufferTensor.java` (file names may vary slightly) — quantized
  tensors. Note the `factors` field that stores per-block scales.

## Check yourself

1. What is the shape of the embedding matrix in terms of `V` and `D`?
2. Why does Jlama keep activations in F32 even when weights are Q4?
3. Why is layout (row-major vs column-major) something the tensor class has
   to know about?

Next: [04-transformer-block.md](04-transformer-block.md).
