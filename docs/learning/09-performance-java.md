# 09 · Why Java? The Panama Vector API and friends

> **Goal.** Understand why Jlama can be competitive with C++ inference
> engines despite being pure Java, and what the JDK features behind that are.

## The pitch

A few years ago, "high-performance LLM inference in Java" would have been
a joke. Today it's plausible because the JDK has shipped (or is shipping):

1. **JEP 448: Vector API** (`jdk.incubator.vector`). First-class SIMD with
   AVX2/AVX-512/NEON intrinsics. This is what closes most of the gap to C.
2. **JEP 454: Foreign Function & Memory API**. Replaces `sun.misc.Unsafe`
   and JNI. Memory-mapped files become safe, fast, and ergonomic.
3. **Project Loom**: cheap virtual threads. Useful for the request/serving
   side, less for the inference kernels themselves.

Jlama uses 1 and 2 heavily.

## Why SIMD matters for inference

Every matmul ultimately reduces to a fused-multiply-add over `float[]`:

```java
for (int i = 0; i < n; i++)
    acc[k] += a[i] * b[i];
```

Scalar code does one multiply-add per cycle. AVX2 (256-bit) does **eight**
float multiply-adds per instruction. AVX-512 does **sixteen**. ARM NEON
(128-bit) does four. Over a 4096-element dot product, that's an 8–16×
speedup if your code can express it.

The JIT *sometimes* auto-vectorizes simple loops, but only the most trivial
ones. For the loops Jlama needs (mixed dtypes, unrolling, prefetch hints,
horizontal reductions) you want explicit SIMD intent.

## The Vector API in 30 seconds

```java
import jdk.incubator.vector.*;

static final VectorSpecies<Float> SP = FloatVector.SPECIES_PREFERRED;
// SP.length() is 8 on AVX2, 16 on AVX-512, 4 on NEON

static float dot(float[] a, float[] b) {
    int upper = SP.loopBound(a.length);
    FloatVector acc = FloatVector.zero(SP);
    int i = 0;
    for (; i < upper; i += SP.length()) {
        FloatVector va = FloatVector.fromArray(SP, a, i);
        FloatVector vb = FloatVector.fromArray(SP, b, i);
        acc = va.fma(vb, acc);                 // fused multiply-add
    }
    float sum = acc.reduceLanes(VectorOperators.ADD);
    for (; i < a.length; i++) sum += a[i] * b[i];   // tail
    return sum;
}
```

That code becomes one tight SIMD inner loop the JIT compiles to native
vector instructions. The `SPECIES_PREFERRED` value adapts to the CPU's
actual vector width — same source on x86 and ARM.

For Q8/Q4 it's a bit fancier: you load int8/int4, widen to int, multiply
by scale, fuse-multiply-add into a float accumulator. Jlama's quantized
kernels do exactly this with hundreds of variants.

## Memory: `MemorySegment` and `mmap`

Loading a 4 GB model file the Java way used to involve either:
- `FileChannel.map` returning `MappedByteBuffer` (limited to 2 GB segments,
  unsafe lifetime), or
- copying everything onto the heap (no thank you).

`MemorySegment` (FFM API) gives you a typed view of any address range —
heap, off-heap, mmap'd, or native. A `.safetensors` file is opened once
as one segment, then sliced into per-tensor sub-segments without copies.
The GC doesn't scan them. Tensor objects hold their segment plus a small
offset/length pair.

Jlama's `AbstractTensor` subclasses are basically `{ MemorySegment data,
shape, dtype, scales? }`.

## Avoiding allocation on the hot path

GC pauses kill latency. The decode loop in Jlama is careful to:
- Reuse pre-allocated activation tensors per layer (sized for the max
  expected batch).
- Allocate the KV cache once per session and slice into it (paged
  attention helps here).
- Avoid autoboxing and varargs in tensor methods.

If you `jfr`-profile inference you should see almost no allocations during
decode.

## Multiple backends

Jlama can pick a backend at runtime:

- **Panama Vector** (default, pure Java, JDK 21+).
- **Native SIMD** via JNI to hand-written C kernels (jlama-native module),
  useful where the JIT under-vectorizes a specific shape.
- **WebGPU** (experimental, via JNI). For GPU acceleration on consumer
  hardware where CUDA is overkill.

The backend selection is one factory away from the tensor operations layer;
each backend implements the same interface.

## Read the code

- `jlama-core/src/main/java/com/github/tjake/jlama/tensor/operations/PanamaTensorOperations.java`
  (lines 33–2821) — the Vector API implementation. Massive file: each
  method handles a specific (lhs dtype, rhs dtype, op) combination. Look
  for `dotProductF32_Q4` or similar names.
- `jlama-native/src/main/java/com/github/tjake/jlama/tensor/operations/NativeSimdTensorOperations.java`
  (lines 31–436) — the JNI entry into hand-written C.
- The `pom.xml` at the repo root pins **Java 21** (`pom.xml:244`). The
  `--add-modules jdk.incubator.vector` flag has to be passed to the JVM to
  enable the Vector API; the `run-cli.sh` script does this.

## Check yourself

1. Why is a SIMD-aware dot product faster than the same loop a JIT
   auto-vectorizes? (Answer: it isn't always — but auto-vectorization is
   unreliable for the kernels Jlama needs.)
2. What does `MemorySegment` enable that `MappedByteBuffer` doesn't?
3. Why is allocation-free hot path code important during decode?

Next: [10-safetensors-and-loading.md](10-safetensors-and-loading.md).
