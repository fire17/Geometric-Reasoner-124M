package dev.fire17.geometric.ml

import kotlin.math.exp
import kotlin.math.ln
import kotlin.random.Random

/**
 * The three primitives the latent chain needs. OnnxReasoner implements this with ONNX Runtime;
 * unit tests implement it with a tiny deterministic causal toy model.
 */
interface LatentBackend {
    val dim: Int
    val maxPositions: Int
    /** out[off until off+dim] = tok_emb[tokenId] + pos_emb[position]. */
    fun embed(tokenId: Int, position: Int, out: FloatArray, off: Int)
    /** blocks + ln_f over emb[0 until t*dim] (causal). Returns hidden [t*dim]. */
    fun blocks(emb: FloatArray, t: Int): FloatArray
    /** Untied lm_head on ONE hidden row [dim] -> logits [vocab]. */
    fun lmHead(hidden: FloatArray): FloatArray
}

/**
 * Open (autoregressive) generation in the AR latent regime, following
 * AR_LATENT_OPEN_GENERATION.md (Paper 9) and the upstream MLX `generate`:
 *
 *   ids = question + "\n" + <start> + <latent>x4 + <end> + "###" + " "
 *   prefill:   4 latent-update passes (slot lp_i <- hidden[lp_i - 1] of pass i), exactly as
 *              v5_chain_forward / OnnxReasoner.infer.
 *   step k:    hidden = blocks(inputs_embeds[0..T)); logits = lm_head(hidden[T-1]);
 *              pick a token; append tok_emb[token] + pos_emb[T]; T++.
 *   The FIRST step reads logits at answer_position (the " " slot), i.e. the True/False slot.
 *
 * The upstream MLX `generate` re-runs the whole K+1 chain for every new token. Because attention
 * is causal and every latent slot sits BEFORE the appended tokens, re-running the chain recomputes
 * exactly the same latent embeddings, so this loop keeps the filled latents in inputs_embeds and
 * runs ONE blocks pass per token (no KV cache). LatentGeneratorTest checks this equivalence against
 * a full re-run on a causal toy backend.
 */
class LatentGenerator(private val backend: LatentBackend) {
    private val d = backend.dim

    class Session internal constructor(val emb: FloatArray, var t: Int, val ids: MutableList<Int>) {
        fun copy() = Session(emb.copyOf(), t, ids.toMutableList())
    }

    data class Config(
        val maxNewTokens: Int = 48,
        /** <= 0 means greedy (argmax). */
        val temperature: Float = 0f,
        /** <= 0 means no top-k filter. */
        val topK: Int = 0,
        val seed: Long = 17L,
        val eosId: Int = 50256,
    )

    data class Step(
        val index: Int,
        val position: Int,
        val id: Int,
        /** Probability of the chosen token under the (untempered) softmax. */
        val prob: Float,
        /** Top-5 (id, prob) under the untempered softmax. */
        val top: List<Pair<Int, Float>>,
        val ms: Long,
    )

    enum class Stop { EOS, MAX_TOKENS, CONTEXT_FULL, CANCELLED, STOP_RULE }

    data class Result(
        val promptIds: IntArray,
        val generated: List<Int>,
        val steps: List<Step>,
        val stop: Stop,
        val prefillMs: Long,
        val genMs: Long,
    ) {
        val tokensPerSec: Float get() = if (genMs <= 0) 0f else steps.size * 1000f / genMs
    }

    /** Pass-0 embeddings + the K latent-update passes. */
    fun prefill(ids: IntArray, latentPositions: IntArray): Session {
        require(ids.size <= backend.maxPositions) { "prompt is ${ids.size} tokens > ${backend.maxPositions}" }
        val emb = FloatArray(backend.maxPositions * d)
        for (p in ids.indices) backend.embed(ids[p], p, emb, p * d)
        val t = ids.size
        for (lp in latentPositions) {
            val h = backend.blocks(emb, t)
            System.arraycopy(h, (lp - 1) * d, emb, lp * d, d)
        }
        return Session(emb, t, ids.toMutableList())
    }

    /** One blocks pass over the current sequence, lm_head at the last position. */
    fun nextLogits(s: Session): FloatArray {
        val h = backend.blocks(s.emb, s.t)
        return backend.lmHead(h.copyOfRange((s.t - 1) * d, s.t * d))
    }

    fun append(s: Session, id: Int) {
        check(s.t < backend.maxPositions) { "context full" }
        backend.embed(id, s.t, s.emb, s.t * d)
        s.ids.add(id)
        s.t++
    }

    fun generate(
        ids: IntArray,
        latentPositions: IntArray,
        cfg: Config,
        cancelled: () -> Boolean = { false },
        stopRule: (List<Int>) -> Boolean = { false },
        onPrefill: (Long) -> Unit = {},
        onStep: (Step) -> Unit = {},
    ): Result {
        val t0 = System.nanoTime()
        val s = prefill(ids, latentPositions)
        val prefillMs = (System.nanoTime() - t0) / 1_000_000
        onPrefill(prefillMs)
        val rng = Random(cfg.seed)
        val out = ArrayList<Int>()
        val steps = ArrayList<Step>()
        val g0 = System.nanoTime()
        var stop = Stop.MAX_TOKENS
        while (true) {
            if (out.size >= cfg.maxNewTokens) { stop = Stop.MAX_TOKENS; break }
            if (cancelled()) { stop = Stop.CANCELLED; break }
            val st = System.nanoTime()
            val logits = nextLogits(s)
            val probs = softmax(logits)
            val id = sample(logits, cfg, rng)
            val step = Step(out.size, s.t, id, probs[id], topK(probs, 5), (System.nanoTime() - st) / 1_000_000)
            steps.add(step)
            onStep(step)
            if (id == cfg.eosId) { stop = Stop.EOS; break }
            out.add(id)
            if (stopRule(out)) { stop = Stop.STOP_RULE; break }
            if (s.t >= backend.maxPositions) { stop = Stop.CONTEXT_FULL; break }
            append(s, id)
        }
        return Result(ids, out, steps, stop, prefillMs, (System.nanoTime() - g0) / 1_000_000)
    }

    data class Scored(
        val label: String,
        val tokens: IntArray,
        /** sum_j log p(c_j | prefix, c_<j). */
        val totalLogProb: Double,
        /** log p(c_0 | prefix) over the full vocabulary (the True/False-style readout). */
        val firstLogProb: Double,
        val perToken: DoubleArray,
    )

    /**
     * Constrained choice: score each candidate continuation at the answer position, the same way the
     * True/False readout works. The first token's logprob comes from the shared readout pass; every
     * further token of a multi-token candidate costs one more blocks pass.
     */
    fun scoreCandidates(ids: IntArray, latentPositions: IntArray, candidates: List<Pair<String, IntArray>>): List<Scored> {
        val base = prefill(ids, latentPositions)
        val first = logSoftmax(nextLogits(base))
        return candidates.map { (label, toks) ->
            require(toks.isNotEmpty()) { "empty candidate $label" }
            val per = DoubleArray(toks.size)
            per[0] = first[toks[0]]
            if (toks.size > 1) {
                val s = base.copy()
                for (j in 1 until toks.size) {
                    append(s, toks[j - 1])
                    per[j] = logSoftmax(nextLogits(s))[toks[j]]
                }
            }
            Scored(label, toks, per.sum(), per[0], per)
        }
    }

    companion object {
        fun softmax(x: FloatArray): FloatArray = OnnxReasoner.softmax(x)

        fun logSoftmax(x: FloatArray): DoubleArray {
            var m = Double.NEGATIVE_INFINITY
            for (v in x) if (v > m) m = v.toDouble()
            var s = 0.0
            for (v in x) s += exp(v - m)
            val lse = m + ln(s)
            return DoubleArray(x.size) { x[it] - lse }
        }

        fun topK(probs: FloatArray, k: Int): List<Pair<Int, Float>> =
            probs.indices.sortedByDescending { probs[it] }.take(k).map { it to probs[it] }

        fun argmax(x: FloatArray): Int {
            var b = 0
            for (i in 1 until x.size) if (x[i] > x[b]) b = i
            return b
        }

        /** Greedy when temperature <= 0; otherwise temperature softmax restricted to top-k. */
        fun sample(logits: FloatArray, cfg: Config, rng: Random): Int {
            if (cfg.temperature <= 0f) return argmax(logits)
            val order = logits.indices.sortedByDescending { logits[it] }
            val pool = if (cfg.topK > 0) order.take(cfg.topK) else order
            val m = logits[pool[0]]
            val w = DoubleArray(pool.size) { exp(((logits[pool[it]] - m) / cfg.temperature).toDouble()) }
            var r = rng.nextDouble() * w.sum()
            for (i in pool.indices) { r -= w[i]; if (r <= 0) return pool[i] }
            return pool.last()
        }

        /** Shares of a candidate set: softmax over the candidates' total logprobs. */
        fun shares(scored: List<Scored>): List<Double> {
            if (scored.isEmpty()) return emptyList()
            val m = scored.maxOf { it.totalLogProb }
            val e = scored.map { exp(it.totalLogProb - m) }
            val s = e.sum()
            return e.map { it / s }
        }
    }
}
