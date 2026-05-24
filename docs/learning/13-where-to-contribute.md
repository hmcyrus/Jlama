# 13 · Where to contribute next

> **Goal.** Convert the study into a concrete first PR.

If you finished chapters 01–12 and ran the mini-project, you now have
roughly the mental model the maintainers had when they wrote Jlama. The
fastest way to consolidate it is to ship something small and useful.

## Pick a starter ticket

In rough order of difficulty:

### Difficulty 1 — Documentation & ergonomics
Easy wins that let you exercise the full build/test/PR loop on real code
without needing to touch the math.

- Improve `DEVELOPER_GUIDE.md` with anything that tripped you up during
  setup. (You're the one with fresh eyes; you'll find more than the
  maintainers can.)
- Add `--help` examples to CLI subcommands you used.
- Fix typos / dead links in `README.md` and `docs/`.

### Difficulty 2 — Add a sampler option
You wrote a sampler in `TinyTransformer.java`. Now port one new option
into Jlama:

- A **repetition penalty** flag (chapter 07): divide logits of recently-seen
  tokens by a factor before sampling.
- A **min-p** sampler: keep tokens with `p >= min_p * max_p`. Variant of
  top-p that's argued to be more robust.

These are localized to `AbstractModel.java` plus the CLI command that
parses sampling flags.

### Difficulty 3 — Add a model
Jlama already supports Llama, Mistral, Mixtral, Gemma, Granite, GPT-2,
BERT, Qwen2. To add another:

1. Find a small, popular HF model that maps cleanly onto one of those
   architectures (e.g. a new Qwen variant).
2. Map its `config.json` to a Jlama `ModelConfig`.
3. Subclass the closest existing model class; override only what differs
   (often: scaling factors, special tokens, RoPE base).
4. Add an integration test in `jlama-tests`.

Look at how `LlamaModel` and `MistralModel` differ for reference — it's
much less code than you'd think.

### Difficulty 4 — Performance work
- Profile a hot kernel with `async-profiler` or `JMH`. Beat the current
  implementation by 5% on a documented benchmark.
- Add a Vector API kernel for a (dtype × dtype × op) combo that currently
  falls back to scalar.

### Difficulty 5 — Distributed / native / GPU
Bigger lift; needs more system context. Read `jlama-net` end-to-end first.
The WebGPU backend is experimental and probably has the highest
"interesting work per line" ratio if you have a Vulkan/WebGPU background.

## Process

The `DEVELOPER_GUIDE.md` has the canonical setup, build, test, and PR
checklist. Follow it. In short:

1. Fork tjake/jlama, branch off `main`.
2. `./mvnw clean package` should pass before you start.
3. Make your change.
4. Add a test (or extend an existing one) in `jlama-tests`.
5. `./mvnw verify` should pass after.
6. Open a PR against `tjake/jlama:main` with a clear title and short body.

## Where to ask

- The repo's issue tracker is the canonical place.
- The README links a Discord server. Ask before sinking time into a
  larger change — coordination beats wasted work.

## Where this study plan ends

You started not knowing how LLM inference worked. You now:

- Can describe the seven boxes of an inference pipeline cold.
- Can read attention code without flinching at RoPE or KV caches.
- Know what quantization actually does to a `float`.
- Know why Java got fast enough to do this.
- Have a working transformer in 300 lines you wrote (or modified) yourself.

That's the minimum required to be useful on this codebase. Now go ship a
PR.
