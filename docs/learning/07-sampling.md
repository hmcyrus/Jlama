# 07 · Sampling: turning logits into text

> **Goal.** Understand what the model's output actually looks like, and what
> "temperature" / "top-k" / "top-p" mean in code.

## What the model produces

After the final block, the final RMSNorm, and the lm_head matmul, you have
**logits**: an unnormalized score for every token in the vocabulary.

```
logits : float[V]      (V is e.g. 32 000 for Llama-2, 128 000 for Llama-3)
```

For *next-token* generation we only care about the logits at the *last*
sequence position (the one corresponding to the most recently generated
token). Earlier positions' logits are not used during decode — they were
used during prefill for parallelism, but the cache now contains everything
needed to forget them.

So the sampler's input is one `float[V]` per step.

## Argmax sampling (greedy)

The simplest sampler:

```java
int sample(float[] logits) {
    int best = 0;
    float bestV = logits[0];
    for (int i = 1; i < logits.length; i++) {
        if (logits[i] > bestV) { bestV = logits[i]; best = i; }
    }
    return best;
}
```

Deterministic. Often boring — generates repetitive text. Useful when you
want reproducibility (e.g. evaluation).

## Probabilistic sampling

Turn logits into probabilities and draw from the distribution:

```java
int sample(float[] logits) {
    float[] p = softmax(logits);
    float r = rng.nextFloat();
    float cum = 0;
    for (int i = 0; i < p.length; i++) {
        cum += p[i];
        if (r < cum) return i;
    }
    return p.length - 1;  // floating-point fallback
}
```

`softmax`:

```java
float[] softmax(float[] x) {
    float m = max(x);                       // for numerical stability
    float sum = 0;
    float[] e = new float[x.length];
    for (int i = 0; i < x.length; i++) {
        e[i] = (float) Math.exp(x[i] - m);
        sum += e[i];
    }
    for (int i = 0; i < x.length; i++) e[i] /= sum;
    return e;
}
```

The `- max(x)` trick keeps `exp` from overflowing. Standard.

## Temperature

Divide logits by `T` before softmax:

```
p_i = softmax(logits / T)
```

- `T = 0` → degenerates to argmax (the highest-logit token wins always).
- `T = 1` → use the model's native distribution.
- `T > 1` → smoother distribution, more random.
- `T < 1` → sharper distribution, more confident.

Common defaults: `0.7` for chat, `1.0` for creative writing, `0.0` for code.

## Top-k

Keep only the `k` highest-logit tokens, set the rest to `-inf` before
softmax. Then sample from those `k`.

```java
// argpartition: find top-k indices
int[] top = topKIndices(logits, k);
float[] subset = new float[k];
for (int i = 0; i < k; i++) subset[i] = logits[top[i]];
// softmax + draw from subset, then look up the original id
```

Cuts off the long tail of unlikely tokens, which often contain garbage.
Typical k: 40–100.

## Top-p (nucleus) sampling

Variable cutoff: keep the smallest set of tokens whose cumulative probability
exceeds `p` (e.g. 0.9). The set adapts to how peaked the distribution is —
when the model is confident, you sample from few tokens; when uncertain,
from many.

```java
float[] probs = softmax(logits);
// sort indices by probs descending
int[] order = argsortDesc(probs);
float cum = 0;
int cutoff = 0;
for (int i = 0; i < order.length; i++) {
    cum += probs[order[i]];
    cutoff = i + 1;
    if (cum >= p) break;
}
// keep first `cutoff` entries in `order`, renormalize, sample
```

Usually used *together with* temperature. Common: `T=0.7, top_p=0.9`.

## Repetition penalty (a heuristic)

Divide the logits of tokens already in the recent context by a factor
`>1` (e.g. `1.1`) before sampling. Discourages exact repetition. Easy to
overdo — too high and the model starts inventing rare tokens.

## Greedy decoding vs. beam search

Beam search keeps the top-`B` partial sequences at every step and picks the
highest-overall-likelihood one at the end. Common in translation and code,
rare in chat (it makes outputs blandly average). Jlama focuses on
single-sample sampling.

## Read the code

- `jlama-core/src/main/java/com/github/tjake/jlama/model/AbstractModel.java`
  — `sample()` at lines **443–448**: the temperature-based sampler. Look
  upward at `generate()` (around line 516) to see how it's called in the
  decode loop.
- `jlama-cli/src/main/java/com/github/tjake/jlama/cli/commands/` — top-k /
  top-p flag plumbing (the CLI exposes them).

## Check yourself

1. With `T = 0`, what does the sampler reduce to?
2. Why subtract `max(x)` before computing `exp(x)` in softmax?
3. What's the difference between top-k and top-p, and why might top-p
   be a better default for chat?

Next: [08-quantization.md](08-quantization.md).
