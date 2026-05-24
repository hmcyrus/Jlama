// TinyTransformer.java
//
// A pure-Java, single-file, character-level transformer language model with
// random (seeded) weights. Demonstrates every step of LLM inference end-to-end:
//
//     tokenize -> embed -> [RMSNorm -> attention(RoPE, KV cache) -> + ->
//                            RMSNorm -> SwiGLU FFN -> +] x L -> RMSNorm ->
//                          lm_head -> sample -> append -> repeat
//
// This file accompanies docs/learning/mini-project/README.md. Each method maps
// to a real file in Jlama; see the table in the README.
//
// Run (requires Java 21+):
//
//     java TinyTransformer.java
//     java TinyTransformer.java "your prompt" 40
//
// The output is gibberish (the weights are random), but the *machinery* is the
// same as a real LLM. The goal is to make every concept concrete.

import java.util.Random;
import java.nio.charset.StandardCharsets;

public class TinyTransformer {

    // -------- Model hyperparameters --------
    static final int D       = 32;          // model dimension
    static final int H       = 2;           // attention heads
    static final int DH      = D / H;       // per-head dimension (must be even for RoPE)
    static final int INTERM  = 64;          // FFN intermediate dimension
    static final int L       = 2;           // number of transformer blocks
    static final int VOCAB   = 128;         // ASCII range
    static final int MAX_T   = 256;         // max sequence length the cache can hold
    static final float ROPE_BASE = 10000f;

    // -------- Weights (initialized in initWeights) --------
    static float[][]     embedTable;        // [VOCAB][D]
    static float[]       finalNormGain;     // [D]
    static float[][]     lmHead;            // [VOCAB][D]  (untied)
    static float[][]     attnNormGain;      // [L][D]
    static float[][]     ffnNormGain;       // [L][D]
    static float[][][]   Wq, Wk, Wv, Wo;    // [L][D][D]
    static float[][][]   Wgate, Wup;        // [L][INTERM][D]
    static float[][][]   Wdown;             // [L][D][INTERM]

    // -------- RoPE precomputed tables --------
    static float[][] ropeCos;               // [MAX_T][DH/2]
    static float[][] ropeSin;               // [MAX_T][DH/2]

    // -------- KV cache: one per layer --------
    static class KVCache {
        final float[][] K = new float[MAX_T][D];   // K[pos][:] for each cached position
        final float[][] V = new float[MAX_T][D];
        int t = 0;                                  // number of positions currently filled
    }
    static KVCache[] caches;

    public static void main(String[] args) {
        String prompt = args.length > 0 ? args[0] : "hello";
        int    maxNew = args.length > 1 ? Integer.parseInt(args[1]) : 20;

        initWeights(42L);
        precomputeRope();
        caches = new KVCache[L];
        for (int l = 0; l < L; l++) caches[l] = new KVCache();

        int[] promptIds = encode(prompt);
        if (promptIds.length + maxNew > MAX_T) {
            throw new IllegalArgumentException("prompt + generation exceeds MAX_T=" + MAX_T);
        }

        // Prefill: feed prompt tokens one at a time, populating the KV cache.
        // (A production engine processes the whole prompt in one fused matmul;
        //  we go one-at-a-time to keep the code uniform with decode.)
        float[] logits = null;
        for (int id : promptIds) logits = forwardOne(id);

        // Decode: argmax-sample one token, append, repeat.
        StringBuilder out = new StringBuilder(prompt);
        for (int i = 0; i < maxNew; i++) {
            int next = argmax(logits);
            out.append((char) next);
            logits = forwardOne(next);
        }

        System.out.println("prompt:    " + prompt);
        System.out.println("generated: " + out);
    }

    // --------------------------------------------------------------------
    // Forward pass for ONE token. Updates the KV cache. Returns logits[VOCAB].
    // --------------------------------------------------------------------
    static float[] forwardOne(int tokenId) {
        int pos = caches[0].t;                     // this token's position
        float[] x = embed(tokenId);                // [D]

        for (int l = 0; l < L; l++) {
            // --- Attention sub-block (pre-norm + residual) ---
            float[] xn  = rmsNorm(x, attnNormGain[l]);
            float[] att = attention(xn, pos, l);
            for (int i = 0; i < D; i++) x[i] += att[i];

            // --- FFN sub-block (pre-norm + residual) ---
            float[] xn2 = rmsNorm(x, ffnNormGain[l]);
            float[] ff  = ffn(xn2, l);
            for (int i = 0; i < D; i++) x[i] += ff[i];
        }

        x = rmsNorm(x, finalNormGain);

        // lm_head: project D-dim hidden state to VOCAB-dim logits
        float[] logits = new float[VOCAB];
        for (int v = 0; v < VOCAB; v++) {
            float s = 0;
            for (int d = 0; d < D; d++) s += lmHead[v][d] * x[d];
            logits[v] = s;
        }
        return logits;
    }

    // --------------------------------------------------------------------
    // Multi-head causal self-attention with RoPE and KV cache.
    //   xn  : pre-normalized input vector (length D)
    //   pos : current token's absolute position (0-based)
    //   l   : layer index
    // --------------------------------------------------------------------
    static float[] attention(float[] xn, int pos, int l) {
        // 1. Q/K/V projections
        float[] q = matVec(Wq[l], xn);
        float[] k = matVec(Wk[l], xn);
        float[] v = matVec(Wv[l], xn);

        // 2. RoPE on Q and K (V is NOT rotated)
        applyRope(q, pos);
        applyRope(k, pos);

        // 3. Write k, v into the cache at this position
        KVCache c = caches[l];
        System.arraycopy(k, 0, c.K[pos], 0, D);
        System.arraycopy(v, 0, c.V[pos], 0, D);
        c.t = pos + 1;

        // 4. Per-head scaled dot-product over positions 0..pos (causal mask
        //    enforced implicitly by only scoring against cached entries).
        float[] out = new float[D];
        float scale = 1f / (float) Math.sqrt(DH);

        for (int h = 0; h < H; h++) {
            int base = h * DH;
            float[] scores = new float[pos + 1];
            for (int t = 0; t <= pos; t++) {
                float s = 0;
                for (int d = 0; d < DH; d++) {
                    s += q[base + d] * c.K[t][base + d];
                }
                scores[t] = s * scale;
            }
            float[] a = softmax(scores);
            for (int t = 0; t <= pos; t++) {
                float w = a[t];
                for (int d = 0; d < DH; d++) {
                    out[base + d] += w * c.V[t][base + d];
                }
            }
        }

        // 5. Output projection
        return matVec(Wo[l], out);
    }

    // --------------------------------------------------------------------
    // SwiGLU FFN: down( silu(gate(x)) * up(x) )
    // --------------------------------------------------------------------
    static float[] ffn(float[] xn, int l) {
        float[] gate = matVec(Wgate[l], xn);    // [INTERM]
        float[] up   = matVec(Wup[l],   xn);    // [INTERM]
        float[] mid  = new float[INTERM];
        for (int i = 0; i < INTERM; i++) {
            float g = gate[i];
            float silu = g / (1f + (float) Math.exp(-g));
            mid[i] = silu * up[i];
        }
        return matVec(Wdown[l], mid);            // [D]
    }

    // --------------------------------------------------------------------
    // RoPE: rotate each (v[base+2i], v[base+2i+1]) pair by angle pos*theta_i
    // --------------------------------------------------------------------
    static void applyRope(float[] v, int pos) {
        for (int h = 0; h < H; h++) {
            int base = h * DH;
            for (int i = 0; i < DH / 2; i++) {
                float c = ropeCos[pos][i];
                float s = ropeSin[pos][i];
                float a = v[base + 2 * i];
                float b = v[base + 2 * i + 1];
                v[base + 2 * i]     = a * c - b * s;
                v[base + 2 * i + 1] = a * s + b * c;
            }
        }
    }

    static void precomputeRope() {
        int half = DH / 2;
        ropeCos = new float[MAX_T][half];
        ropeSin = new float[MAX_T][half];
        for (int pos = 0; pos < MAX_T; pos++) {
            for (int i = 0; i < half; i++) {
                double theta = 1.0 / Math.pow(ROPE_BASE, (2.0 * i) / DH);
                double angle = pos * theta;
                ropeCos[pos][i] = (float) Math.cos(angle);
                ropeSin[pos][i] = (float) Math.sin(angle);
            }
        }
    }

    // --------------------------------------------------------------------
    // RMSNorm: x * gain / sqrt(mean(x^2) + eps)
    // --------------------------------------------------------------------
    static float[] rmsNorm(float[] x, float[] gain) {
        float ms = 0;
        for (float v : x) ms += v * v;
        ms /= x.length;
        float invRms = 1f / (float) Math.sqrt(ms + 1e-6f);
        float[] out = new float[x.length];
        for (int i = 0; i < x.length; i++) out[i] = x[i] * invRms * gain[i];
        return out;
    }

    // --------------------------------------------------------------------
    // out[i] = sum_j W[i][j] * x[j]    (row-major matrix × vector)
    // --------------------------------------------------------------------
    static float[] matVec(float[][] W, float[] x) {
        float[] out = new float[W.length];
        for (int i = 0; i < W.length; i++) {
            float s = 0;
            float[] Wi = W[i];
            for (int j = 0; j < x.length; j++) s += Wi[j] * x[j];
            out[i] = s;
        }
        return out;
    }

    // --------------------------------------------------------------------
    // Numerically stable softmax
    // --------------------------------------------------------------------
    static float[] softmax(float[] x) {
        float m = x[0];
        for (int i = 1; i < x.length; i++) if (x[i] > m) m = x[i];
        float sum = 0;
        float[] e = new float[x.length];
        for (int i = 0; i < x.length; i++) { e[i] = (float) Math.exp(x[i] - m); sum += e[i]; }
        for (int i = 0; i < x.length; i++) e[i] /= sum;
        return e;
    }

    static int argmax(float[] x) {
        int best = 0;
        float bestV = x[0];
        for (int i = 1; i < x.length; i++) if (x[i] > bestV) { bestV = x[i]; best = i; }
        return best;
    }

    // --------------------------------------------------------------------
    // Toy tokenizer: ASCII byte == token id. Real tokenizers (BPE/WordPiece)
    // are far more interesting; see chapter 02.
    // --------------------------------------------------------------------
    static int[] encode(String s) {
        byte[] b = s.getBytes(StandardCharsets.US_ASCII);
        int[] out = new int[b.length];
        for (int i = 0; i < b.length; i++) out[i] = b[i] & 0x7F;
        return out;
    }

    // --------------------------------------------------------------------
    // Embedding lookup: return a COPY of row tokenId from the embed table
    // (the model mutates the activation in place, so we don't want to
    // accidentally mutate the embedding matrix).
    // --------------------------------------------------------------------
    static float[] embed(int tokenId) {
        return embedTable[tokenId].clone();
    }

    // --------------------------------------------------------------------
    // Weight initialization: small random gaussians. In a real model these
    // come from a SafeTensors file (chapter 10).
    // --------------------------------------------------------------------
    static void initWeights(long seed) {
        Random r = new Random(seed);
        embedTable    = randMat(VOCAB, D, r, 0.02f);
        finalNormGain = ones(D);
        lmHead        = randMat(VOCAB, D, r, 0.02f);
        attnNormGain  = new float[L][];
        ffnNormGain   = new float[L][];
        Wq = new float[L][][]; Wk = new float[L][][];
        Wv = new float[L][][]; Wo = new float[L][][];
        Wgate = new float[L][][]; Wup = new float[L][][]; Wdown = new float[L][][];
        for (int l = 0; l < L; l++) {
            attnNormGain[l] = ones(D);
            ffnNormGain[l]  = ones(D);
            Wq[l] = randMat(D, D, r, 0.02f);
            Wk[l] = randMat(D, D, r, 0.02f);
            Wv[l] = randMat(D, D, r, 0.02f);
            Wo[l] = randMat(D, D, r, 0.02f);
            Wgate[l] = randMat(INTERM, D, r, 0.02f);
            Wup[l]   = randMat(INTERM, D, r, 0.02f);
            Wdown[l] = randMat(D, INTERM, r, 0.02f);
        }
    }

    static float[][] randMat(int rows, int cols, Random r, float std) {
        float[][] m = new float[rows][cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                m[i][j] = (float) (r.nextGaussian() * std);
        return m;
    }

    static float[] ones(int n) {
        float[] o = new float[n];
        java.util.Arrays.fill(o, 1f);
        return o;
    }
}
