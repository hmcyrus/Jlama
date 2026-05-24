# 10 · SafeTensors and model loading

> **Goal.** Understand the file format models are distributed in, and how
> Jlama wires a bundle of files into a runnable model.

## What's in a Hugging Face model repo?

A typical Llama repo on Hugging Face contains, at minimum:

```
config.json                # architecture: D, L, H, intermediate, vocab, etc.
generation_config.json     # default sampling params
tokenizer.json             # tokenizer vocab + merges
tokenizer_config.json      # special tokens, chat template
model.safetensors          # the actual weights  (or sharded:
                           #   model-00001-of-00003.safetensors
                           #   model-00002-of-00003.safetensors
                           #   model.safetensors.index.json)
```

Jlama loads all of these.

## SafeTensors: a sane binary format

Before SafeTensors, people shipped weights as `pytorch_model.bin` — a Python
pickle file. Pickles can execute arbitrary code on load. Loading a model
was a security nightmare. SafeTensors fixes that.

### Layout

A `.safetensors` file is:

```
[ 8 bytes: u64 little-endian header_length N ]
[ N bytes:  UTF-8 JSON header ]
[ rest:     raw tensor bytes, concatenated, no padding ]
```

The JSON header maps **tensor name → metadata**:

```json
{
  "model.layers.0.self_attn.q_proj.weight": {
    "dtype": "BF16",
    "shape": [4096, 4096],
    "data_offsets": [0, 33554432]
  },
  "model.layers.0.self_attn.k_proj.weight": {
    "dtype": "BF16",
    "shape": [4096, 4096],
    "data_offsets": [33554432, 67108864]
  },
  ...
}
```

So loading is:
1. Read the first 8 bytes → header length.
2. Read the header → parse JSON → list of (name, dtype, shape, [start, end]).
3. `mmap` the rest of the file.
4. For each tensor, expose a sub-segment from `start` to `end` with the
   declared dtype and shape.

No code execution, no copy on load, near-zero-allocation. You can load a
70 GB model in milliseconds because nothing is actually read off disk
until pages are touched (the OS handles paging via mmap).

### Sharding

Models too big for a single 50-GB file are split. An `index.json` maps
tensor names → file names. The loader resolves the right file for each
tensor.

### Why "BF16" not "F16"

BF16 (brain float 16) keeps F32's exponent range with reduced mantissa.
It's the GPU-training-friendly format and almost all modern weights ship
as BF16. CPU support for BF16 arithmetic is patchy, so Jlama often
upcasts to F32 on the fly.

## How Jlama assembles a model

```
1. Read config.json -> ModelConfig POJO.
2. Pick the right model class (LlamaModel, MistralModel, ...) based on
   config.model_type.
3. Read tokenizer files -> instantiate the matching Tokenizer subclass.
4. mmap all .safetensors shards -> a Weights object backed by SafeTensorSupport.
5. Construct the model:
    - embedding tensor = weights.get("model.embed_tokens.weight")
    - for l in 0..L:
        - block.qProj  = weights.get("model.layers.l.self_attn.q_proj.weight")
        - ... (all per-layer tensors)
        - if Q4/Q8 requested and weights are F16/F32, quantize on load.
    - final norm gain
    - lm_head (or tied embeddings)
6. Return AbstractModel ready for generate().
```

All of this is lazy w.r.t. memory: only metadata is read; tensor pages
fault in when first touched during a forward pass. That's why model load
appears instant but the first inference is a bit slower.

## On-the-fly quantization

If you pass an F16 model to a Q4-configured inference run, Jlama runs the
PTQ algorithm (chapter 08) on each weight tensor at load time. This adds
a few seconds to startup. The CLI also has a `quantize` subcommand to do
this once and save the result.

## Download flow (the `--auto-download` flag)

The CLI can resolve `tjake/Llama-3.2-1B-Instruct-JQ4` against the Hugging
Face Hub API, download every required file into a local cache, then load
from disk. This uses the public Hub REST API; you'll see normal HTTP code,
not exotic protocol work.

## Read the code

- `jlama-core/src/main/java/com/github/tjake/jlama/safetensors/SafeTensorSupport.java`
  (lines 50–611) — file parsing. `readTensorInfoMap()` at line **54**.
- `jlama-core/src/main/java/com/github/tjake/jlama/safetensors/Weights.java`
  (lines 33–206) — the in-memory weights container.
- `jlama-core/src/main/java/com/github/tjake/jlama/model/llama/LlamaModel.java`
  (lines 35–185) — concrete model assembly. Walk the constructor to see
  every tensor name pulled out of `Weights`.
- `jlama-cli/src/main/java/com/github/tjake/jlama/cli/JlamaCli.java`
  (lines 37–218) — the `main()` and how the CLI bootstraps loading.

## Check yourself

1. Why is SafeTensors safer than pickle?
2. What's in the first 8 bytes of a SafeTensors file?
3. What does mmap-based loading buy you for a 70 GB model?

Next: [11-distributed-inference.md](11-distributed-inference.md).
