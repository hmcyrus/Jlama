# 06 · Feed-forward, SwiGLU, Mixture of Experts

> **Goal.** Understand the FFN — the other half of every transformer block —
> and the MoE generalization that powers Mixtral.

## Classical FFN

A vanilla transformer FFN is two matmuls with a nonlinearity in between:

```java
// Per-token: x is float[D]
float[] hidden = matmul(x, W1);          // shape [4D]   (typical: 4x expansion)
hidden = gelu(hidden);                   // element-wise
float[] out = matmul(hidden, W2);        // shape [D]
return out;
```

`W1` projects `D -> 4D`, `W2` projects back `4D -> D`. The intermediate
size is often 4D (GPT-2, BERT) or some other multiple (Llama uses
`intermediate = 11008` for `D = 4096`, ~2.7×).

The nonlinearity (GeLU, ReLU, SiLU…) is what gives the FFN expressive power.
A stack of pure matmuls would collapse into a single matmul.

## SwiGLU: the Llama/Mistral/Gemma FFN

Modern LLMs use a **gated** FFN. There are *three* weight matrices:

```java
float[] gate  = matmul(x, W_gate);       // [intermediate]
float[] up    = matmul(x, W_up);         // [intermediate]
float[] act   = silu(gate);              // element-wise SiLU
float[] mixed = elemMul(act, up);        // element-wise *
float[] out   = matmul(mixed, W_down);   // [D]
```

`SiLU(x) = x * sigmoid(x)`. The combination `silu(W_gate x) * (W_up x)` is
the "SwiGLU" gate. It's where the name comes from.

Cost: 3 matmuls per FFN instead of 2. Quality is meaningfully better at
the same parameter count, so it won.

Implementation note: at the math level, `W_gate` and `W_up` could be fused
into a single `[2*intermediate, D]` matrix, doing one matmul instead of
two. Some frameworks do this. Jlama keeps them separate to match how
weights are stored in the SafeTensors file.

### A worked SwiGLU

`D=2`, intermediate `=3`. `W_gate = W_up = identity-like` for clarity:

```
W_gate = [[1, 0],
          [0, 1],
          [1, 1]]

W_up   = [[1, 1],
          [-1, 0],
          [0, 1]]

W_down = [[1, 0, 1],
          [0, 1, 1]]

x = [1.0, 0.5]

gate  = W_gate @ x = [1.0, 0.5, 1.5]
up    = W_up   @ x = [1.5, -1.0, 0.5]
act   = silu(gate) = [0.731, 0.311, 1.227]
mixed = act * up   = [1.097, -0.311, 0.614]
out   = W_down @ mixed = [1.097 + 0.614, -0.311 + 0.614] = [1.711, 0.303]
```

## Why FFNs dominate parameter count

In Llama-7B per block:

- Attention: `4 * D * D` = ~67 M
- FFN (SwiGLU): `3 * D * intermediate` = `3 * 4096 * 11008` ≈ 135 M

So FFNs are 2/3 of the per-block weights. Across 32 layers, this is where
most of the model lives. Cutting FFN cost (quantization, MoE) is where
big wins live.

## Mixture of Experts (MoE)

Instead of one FFN per block, have `N` FFNs ("experts") and a tiny
**router** that picks which experts each token goes to.

```java
float[] route = matmul(x, W_route);      // shape [N], one score per expert
int[] picked = topK(route, K);           // pick the K best, K << N (e.g. 2 of 8)
float[] gateW = softmax(route[picked]);  // normalize their weights

float[] out = new float[D];
for (int e : picked) {
    float[] ffnOut = experts[e].forward(x);  // standard SwiGLU FFN
    add(out, ffnOut, gateW[e]);              // weighted sum
}
return out;
```

Properties:

- **Parameters**: huge (all N experts live in RAM).
- **FLOPs per token**: only K experts run, so compute scales with K,
  not N.
- **Quality**: way better than a dense model of the same compute, because
  each expert can specialize.
- **Inference engineering**: routing is dynamic per-token, so batching is
  trickier. Memory bandwidth wins are smaller because every step still
  touches *some* expert.

Mixtral-8x7B: 8 experts, 2 picked per token, ~46 B total params, decoding
cost similar to a ~13 B dense model. Jlama supports MoE.

## Read the code

- `jlama-core/src/main/java/com/github/tjake/jlama/model/MLPBlock.java`
  (lines 32–167) — dense SwiGLU/GeLU FFN. `forward()` at line 106.
- `jlama-core/src/main/java/com/github/tjake/jlama/model/MoEBlock.java`
  (lines 30–169) — MoE routing and weighted-sum aggregation.
- `jlama-core/src/main/java/com/github/tjake/jlama/model/functions/FeedForward.java`
  (lines 26–29) — the common interface both implement.

Useful experiment: search for `silu` and `gelu` in the math package to see
how the activations are implemented.

## Check yourself

1. Why does SwiGLU need three weight matrices when classical FFN needs
   two?
2. In a Mixtral-style 8×7B model with top-2 routing, why is decoding
   roughly as fast as a 13B dense model?
3. Roughly what fraction of a Llama block's weights live in the FFN?

Next: [07-sampling.md](07-sampling.md).
