# 05 · Attention, KV cache, RoPE, GQA, paged attention

> **Goal.** Understand the one mechanism that makes transformers work.
> This is the longest chapter — by design.

## The idea in one line

For each token, mix in information from previous tokens, with weights that
depend on *content*.

A token decides "which earlier tokens are relevant to me?" by computing a
score against each one. The scores become weights (via softmax) and we take
a weighted sum of values from earlier tokens. That weighted sum is what we
add back to the current token's representation.

The clever bit: those scores are computed by a small matrix multiplication
between learned projections of the tokens. The model gets to learn *what*
to attend to.

## Scaled dot-product attention, fully spelled out

For a sequence of `T` tokens with model dim `D`:

1. **Project.** For each token, compute three vectors of dim `Dh`:
   - `q` ("query"): what *am I* looking for?
   - `k` ("key"): what features do I *advertise*?
   - `v` ("value"): what information do I *carry*?

   Three weight matrices: `Wq, Wk, Wv` each of shape `[D, D]`.

   ```
   Q = X @ Wq        // [T, D]
   K = X @ Wk        // [T, D]
   V = X @ Wv        // [T, D]
   ```

2. **Score.** Each query dot-products with each key.

   ```
   S = Q @ K.T / sqrt(Dh)        // [T, T]
   S[i, j] = how much token i should attend to token j
   ```

   The `sqrt(Dh)` scale keeps variances stable so softmax doesn't saturate.

3. **Causal mask.** During decoding, token `i` is not allowed to see future
   tokens (`j > i`). Set those scores to `-infinity` so they become 0
   after softmax.

   ```
   for j > i: S[i, j] = -inf
   ```

4. **Softmax.** Normalize each row of `S` to sum to 1.

   ```
   A = softmax(S, axis=-1)       // [T, T], non-negative, rows sum to 1
   ```

5. **Mix.**

   ```
   O = A @ V                     // [T, D]
   ```

6. **Output projection.** One more matmul.

   ```
   Y = O @ Wo                    // [T, D]   <- this is what we add to the residual
   ```

That's the whole layer.

## Multi-head: do it `H` times in parallel

Instead of one set of `Q/K/V` of dim `D`, split them into `H` heads of
dim `Dh = D/H` and run attention independently per head. Then concatenate.

Why? Different heads can specialize: some learn to track syntax, some
positional patterns, some long-range dependencies. Concatenation lets the
output projection mix them.

Implementation-wise it's just reshaping:

```java
// Q shape [T, D] -> [T, H, Dh] -> permute to [H, T, Dh]
// (same for K, V)
// run scaled dot-product per head -> H outputs of shape [T, Dh]
// concat back to [T, D]
```

In Jlama this is fused into one set of matmuls — no per-head Java loop.

## The KV cache: the trick that makes decode fast

During *decode*, when we generate token `t+1`, we re-run the model with the
whole sequence so far. But every token from positions `0..t-1` produces
the same `K` and `V` it did last step — those depend only on the token's
own input vector, which hasn't changed.

So we **cache** the `K` and `V` tensors per layer per head. Each decode
step only:
- computes `q`, `k`, `v` for the *one* new token,
- appends the new `k, v` to the cache,
- scores the new `q` against *all* cached keys (including itself),
- mixes the values.

Cost per decode step is `O(T)` per layer instead of `O(T^2)`. Without the
KV cache, generating 1000 tokens would be ~500x slower.

Memory cost of the cache (Llama-7B, T=2048, F16):

```
2 (k+v) * L * T * D * 2 bytes
= 2 * 32 * 2048 * 4096 * 2
= 1.07 GB
```

That's why a chat with very long context starts eating RAM — the cache
grows linearly with `T` per active session.

## RoPE: Rotary Position Embedding

Self-attention as written so far is **permutation-equivariant**: shuffle
the input tokens, you get the same outputs in a shuffled order. The model
has no idea what *order* tokens are in. We have to inject position info
somewhere.

Old style: add a learned or sinusoidal "position embedding" to the
embeddings before block 0. Works, but only for positions seen at training,
and the position info gets diluted through the network.

Modern style (Llama, Mistral, Qwen, Gemma): **Rotary Position Embedding
(RoPE)**. Right before scoring, rotate `q` and `k` by an angle that
depends on the token's position. Two tokens at positions `m` and `n` end
up with a relative-position-dependent inner product. Pretty.

Mechanically: split each per-head `q` into pairs `(q0, q1, q2, q3, ...)`,
treat each pair as a 2-D vector, rotate by angle `θ_i * pos`, where
`θ_i = base^(-2i/Dh)`. Same for `k`. `V` is *not* rotated.

```java
// Pseudocode for one (q0, q1) pair at position pos, freq theta:
float angle = pos * theta;
float c = (float) Math.cos(angle);
float s = (float) Math.sin(angle);
float nq0 = q0 * c - q1 * s;
float nq1 = q0 * s + q1 * c;
```

In code you precompute `cos` and `sin` tables for all positions you'll see.

## GQA (Grouped-Query Attention) and MQA

Multi-head attention has the cache cost we just computed. If you reduce
the *number* of K/V heads while keeping the number of Q heads, you save
memory and bandwidth at the cost of a little quality.

- **MHA** (multi-head): `H` Q heads, `H` K heads, `H` V heads.
- **GQA**: `H` Q heads, `Kv < H` K/V heads. Each K/V head is *shared* by
  `H / Kv` Q heads. Llama-3 uses GQA.
- **MQA**: `H` Q heads, 1 K head, 1 V head. Extreme case. PaLM, Falcon.

Code: just shape `K, V` projections smaller and broadcast the K/V across
matching Q heads during scoring.

## Paged attention (lightly)

When you serve many users at once, each one has their own KV cache. Naively
allocating a contiguous slab per session leads to:
- Internal fragmentation (sessions reserve the *max* sequence length).
- External fragmentation (different session lengths).

**Paged attention** stores the KV cache in fixed-size "pages" (e.g. 16
tokens each), and maintains a per-session "page table." Same trick the OS
uses for virtual memory.

Jlama implements paged attention. Inference latency is unaffected; what
changes is allocation flexibility for multi-session serving.

## A worked numeric example

`D=4, H=2, Dh=2, T=3.` Inputs:

```
X = [[1, 0, 1, 0],
     [0, 1, 0, 1],
     [1, 1, 0, 0]]
```

`Wq = Wk = Wv = identity` (4×4).

So `Q = K = V = X.` Per-head split (`H=2`, `Dh=2`):

```
head0 of Q = [[1,0], [0,1], [1,1]]
head0 of K = same
head0 of V = same
```

Scores (head 0):

```
S = Q @ K.T / sqrt(2)

raw:
 row0 dot k0..k2: 1, 0, 1
 row1 dot k0..k2: 0, 1, 1
 row2 dot k0..k2: 1, 1, 2

divide by sqrt(2) ~ 1.414:
 [[0.707, 0,     0.707],
  [0,     0.707, 0.707],
  [0.707, 0.707, 1.414]]
```

Apply causal mask (row `i` keeps only cols `<= i`):

```
[[0.707, -inf,  -inf],
 [0,     0.707, -inf],
 [0.707, 0.707, 1.414]]
```

Softmax each row:

```
row0: [1.000, 0, 0]
row1: softmax([0, 0.707]) = [0.330, 0.670]
row2: softmax([0.707, 0.707, 1.414]) = [0.245, 0.245, 0.510]
```

Multiply by V:

```
O[0] = 1.000*[1,0] = [1, 0]
O[1] = 0.330*[1,0] + 0.670*[0,1] = [0.330, 0.670]
O[2] = 0.245*[1,0] + 0.245*[0,1] + 0.510*[1,1] = [0.755, 0.755]
```

That's head 0's output. Concatenate with head 1's output, multiply by `Wo`,
done.

## Read the code

- `jlama-core/src/main/java/com/github/tjake/jlama/model/CausalSelfAttention.java`
  (lines 33–386) — the whole attention layer.
  - RoPE application happens around lines **245, 252, 289**. Look at the
    `cos`/`sin` table usage.
  - The causal masking is woven into the score loop.
  - KV cache interaction is via `kvBuffer` / `KvBufferCache`.
- `jlama-core/src/main/java/com/github/tjake/jlama/tensor/KvBufferCache.java`
  (lines 48–354) — KV cache layout, paging, lifecycle.
- `jlama-core/src/main/java/com/github/tjake/jlama/model/AbstractModel.java`
  — the `forward()` method (around line 267) calls into the block which
  calls into attention.

## Check yourself

1. Why does the KV cache make decode `O(T)` per step instead of `O(T²)`?
2. What does RoPE rotate, and what doesn't it rotate?
3. What's the difference between MHA, GQA, and MQA, and why does GQA
   help memory bandwidth?
4. In a 32-layer model with `D=4096`, T=2048 context, F16 cache, what's
   the KV cache size? (Answer in the chapter.)

Next: [06-feedforward-and-moe.md](06-feedforward-and-moe.md).
