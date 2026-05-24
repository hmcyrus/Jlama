# 11 · Distributed inference: jlama-net

> **Goal.** Understand the two ways to split an LLM across machines, which
> one jlama-net implements, and how it works at a high level. This chapter
> is shorter — read it once for vocabulary; you don't need to contribute
> here to start.

## Why distribute at all?

A 70 B parameter model in Q4 is ~40 GB. If your single machine can't hold
that in RAM, you split the model across multiple machines. Even if you
*can* fit it, splitting can speed things up by parallelizing the per-token
work.

Two orthogonal axes:

1. **Tensor parallelism**: each *single* matmul gets split across machines.
   Every machine holds a *slice* of every layer. They cooperate per-layer
   with `all-reduce` collectives.
2. **Pipeline parallelism**: layers are partitioned. Machine A holds
   layers 0–15, machine B holds 16–31. Token's activations move A → B,
   then sampling is on B (or sent back).

## What jlama-net does

jlama-net implements **tensor parallelism** with a coordinator/worker
topology over gRPC:

```
       ┌──────────────┐
       │ Coordinator  │  ─── holds tokenizer, sampling, orchestration
       │  (jlama-net) │
       └─────┬────────┘
             │ gRPC: "compute your slice of layer L"
             │
   ┌─────────┴───────┬──────────────┐
   ▼                 ▼              ▼
┌────────┐      ┌────────┐     ┌────────┐
│Worker 0│      │Worker 1│ ... │Worker N│
│ slice  │      │ slice  │     │ slice  │
│ of W   │      │ of W   │     │ of W   │
└────────┘      └────────┘     └────────┘
```

Each worker holds a *vertical slice* of every weight matrix in the model
(e.g. columns 0..D/N-1 for worker 0). At each layer:

- Coordinator broadcasts the activation `x`.
- Each worker computes its partial output.
- Partial outputs are summed (reduce) at the coordinator.
- Coordinator continues.

This means worker count scales **memory** linearly (a 70 B model on 4
workers stores ~17.5 GB each). Compute also scales but communication eats
some of the gain.

## Why not pipeline parallelism?

Pipeline is great for throughput (many requests in flight) but bad for
single-request latency (only one machine is active at a time per layer
unless you micro-batch). For a personal-use inference engine where you
care about token latency, tensor parallelism is the better fit.

## CLI surface

```
jlama cluster-coordinator   # starts the coordinator with a model
jlama cluster-worker        # joins as a worker, downloads its slice
```

The worker is a thin process: receive activation slice, matmul against
local weight slice, send back.

## Read the code

- `jlama-net/src/main/java/com/github/tjake/jlama/net/Coordinator.java`
  (lines 50–232) — the coordinator entry. Read the constructor and the
  request-handling loop.
- `jlama-net/src/main/java/com/github/tjake/jlama/net/Worker.java`
  (lines 51–383) — the worker. Read how it slices its weights at startup
  and how it responds to inference requests.
- The gRPC proto definitions are under `jlama-net/src/main/proto/`.

## Check yourself

1. What's the difference between tensor and pipeline parallelism?
2. Why does jlama-net use tensor parallelism for low-latency inference?
3. If you ran Mixtral 8×7B on 4 workers, roughly how much VRAM/RAM does
   each one need (in Q4)?

Next: [mini-project/README.md](mini-project/README.md) — build a working
transformer in pure Java.
