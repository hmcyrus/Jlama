# 02 · Tokenization: text ↔ ints

> **Goal.** Understand why "tokens" are not words, what BPE does, and what the
> tokenizer files in a Hugging Face repo actually contain.

## The problem

Models can't consume strings. They consume integer ids, which then index into
an embedding table. So we need an injective(ish) function `String -> int[]`
and an inverse `int[] -> String`. That pair is the **tokenizer**.

Naive options:

- **One-byte-per-token.** Vocab of 256. Works, but sequences are very long,
  and the model has to learn the spelling of every word from scratch.
- **One-word-per-token.** Short sequences, but vocab is millions and unseen
  words have no id.

We want a sweet spot: a vocab of ~30k–200k where common pieces ("ing",
" the", "tion") get a single id and rare strings get split into smaller
pieces. The dominant algorithm for this is **Byte-Pair Encoding (BPE)**.

## BPE in five sentences

1. Start with vocabulary = every byte (256 entries).
2. Look at a huge text corpus, count the most common *adjacent pair* of
   current tokens.
3. Add a new token for that pair, e.g. ` t` + `he` → ` the`.
4. Re-tokenize the corpus with the new merge applied. Go to 2.
5. Stop after N merges. N is your final vocab size minus 256.

The result is two artifacts:

- A **vocab**: `id -> bytes` map (e.g. `id=15043 -> " the"`).
- A **merges** list: ordered list of pairs that were merged, e.g.
  `" t" + "he"`, `" w" + "or"`, etc. Order matters because encoding replays
  merges greedily in the order they were learned.

To **encode** a string:

```text
1. Split into bytes (UTF-8).
2. While any adjacent pair appears in merges, apply the *highest-priority*
   merge (earliest learned). Repeat until no merges apply.
3. Emit the ids of the surviving tokens.
```

To **decode**: look up each id's bytes, concatenate, interpret as UTF-8.

That's it. No ML in the tokenizer; it's a pure string algorithm.

## "Byte-level" BPE (what GPT-2/Llama use)

Llama, Mistral, Qwen, GPT all use a flavor called **byte-level BPE**.
The "byte-level" twist:

- Operate on raw UTF-8 bytes, so *any* unicode string can be encoded
  (no UNK token needed).
- Pre-tokenize first using a regex that keeps whitespace attached to the
  following word, e.g. `" hello"` becomes one piece, not `" "` + `"hello"`.
  This is why tokens in vocab dumps often start with a space character (or
  the Ġ symbol in GPT-2's pretty-print).

## WordPiece (the other one you'll see)

BERT-family models use **WordPiece**, a close cousin of BPE. The merge
criterion is slightly different (it greedily picks merges that maximize
training-data likelihood instead of frequency), and the encoder uses a
longest-match-from-front algorithm instead of the BPE merge replay. End
result is similar: a vocab of subword pieces, plus a fast encoder.

Jlama supports both. You'll see them as separate classes.

## A worked example

Suppose the merges learned (in order) are:

```
1.  ' '  + 't'   ->  ' t'
2.  ' '  + 'a'   ->  ' a'
3.  ' t' + 'he'  ->  ' the'
4.  'h'  + 'e'   ->  'he'
```

Encode " the cat":

```
bytes:       ' ', 't', 'h', 'e', ' ', 'c', 'a', 't'
after #1:    ' t', 'h', 'e', ' ', 'c', 'a', 't'
after #2:    ' t', 'h', 'e', ' a', 'c', 't'              (merged ' '+'a')
                                       ^^ wrong order — #2 merges ' '+'a'
                                          but the pair here is ' '+'c' so skip.
                                          Actually scan whole sequence
                                          for highest-priority pair.
after #4:    ' t', 'he', ' ', 'c', 'a', 't'              (merged 'h'+'e')
after #3:    ' the', ' ', 'c', 'a', 't'
no more applicable merges -> stop.

ids: lookup [' the', ' ', 'c', 'a', 't'] in vocab.
```

The subtlety: at each step you scan for the *earliest-learned* merge that
applies anywhere in the sequence, apply it once (or at all positions), and
repeat. Implementations differ in efficiency tricks but the output is the
same.

## What's actually in a tokenizer file?

When you download `tjake/Llama-3.2-1B-Instruct-JQ4` from Hugging Face you
get (among other things) a `tokenizer.json`. Inside, in JSON:

- The vocab map: token string ↔ id.
- The merges list.
- The pre-tokenizer regex.
- "Added tokens" (special markers like `<|begin_of_text|>`, `<|eot_id|>`).
- Decoder rules (how to glue bytes back into a clean string).

Jlama reads this file directly — no Python dependency.

## Special tokens and chat templates

Modern chat models reserve a handful of ids for control markers:

```
<|begin_of_text|>      start of a sequence
<|start_header_id|>    "user" / "assistant" / "system" header opens
<|end_header_id|>      header closes
<|eot_id|>             end of one turn
```

A "chat template" is a Jinja-style template (stored in `tokenizer_config.json`)
that turns a list of `{role, content}` messages into the exact token sequence
the model was trained on. Get this wrong and the model behaves badly.

Jlama applies the chat template for you in the CLI's chat command.

## Read the code

- `jlama-core/src/main/java/com/github/tjake/jlama/safetensors/tokenizer/`
  — all tokenizer code. Look for `BPETokenizer.encode(...)` and
  `WordPieceTokenizer.encode(...)`.
- `jlama-core/src/main/java/com/github/tjake/jlama/safetensors/prompt/`
  — chat-template handling. The `PromptSupport` class is the entry point.

## Tiny exercise (optional, ~10 min)

In a scratch file, implement BPE encoding from a tiny merges list (hard-code
4–5 merges). Encode "hello world". Compare the output to running:

```bash
./mvnw -pl jlama-cli exec:java -Dexec.mainClass=... # (left as exercise)
```

You don't need to use Jlama for this — pure `String` and `List<String>` is
fine.

## Check yourself

1. Why are tokens not words? Why not bytes?
2. What two artifacts define a BPE tokenizer?
3. Why would a chat template matter for inference quality?

Next: [03-embeddings-and-tensors.md](03-embeddings-and-tensors.md).
