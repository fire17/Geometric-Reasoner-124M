package dev.fire17.geometric

import dev.fire17.geometric.ml.LatentBackend
import dev.fire17.geometric.ml.LatentGenerator
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.tanh
import kotlin.random.Random

/**
 * Tiny deterministic CAUSAL toy backend: dim 4, vocab 16, 64 positions.
 * hidden[t] = tanh(mean(emb[0..t])) so output at t depends only on positions <= t.
 */
private class LatentToyBackend(seed: Int = 1234) : LatentBackend {
    override val dim = 4
    override val maxPositions = 64
    val vocab = 16
    private val rng = Random(seed)
    private val tok = Array(vocab) { FloatArray(dim) { (rng.nextFloat() * 2f - 1f) * 1.5f } }
    private val pos = Array(maxPositions) { FloatArray(dim) { (rng.nextFloat() * 2f - 1f) * 0.5f } }
    private val head = Array(vocab) { FloatArray(dim) { (rng.nextFloat() * 2f - 1f) * 3f } }

    override fun embed(tokenId: Int, position: Int, out: FloatArray, off: Int) {
        for (i in 0 until dim) out[off + i] = tok[tokenId][i] + pos[position][i]
    }

    override fun blocks(emb: FloatArray, t: Int): FloatArray {
        val h = FloatArray(t * dim)
        val sum = FloatArray(dim)
        for (p in 0 until t) {
            for (i in 0 until dim) {
                sum[i] += emb[p * dim + i]
                h[p * dim + i] = tanh(sum[i] / (p + 1))
            }
        }
        return h
    }

    override fun lmHead(hidden: FloatArray): FloatArray =
        FloatArray(vocab) { v -> var s = 0f; for (i in 0 until dim) s += head[v][i] * hidden[i]; s }
}

class LatentGeneratorTest {
    private val latentId = 7
    private val latents = intArrayOf(3, 4, 5, 6)
    private val ids = intArrayOf(1, 2, 9, latentId, latentId, latentId, latentId, 11, 12, 0)

    private fun greedy(n: Int, eos: Int = -1) =
        LatentGenerator.Config(maxNewTokens = n, temperature = 0f, eosId = eos)

    /** Naive reference: rebuild the full sequence from scratch every step and redo the latent passes. */
    private fun naiveGreedy(b: LatentToyBackend, prompt: IntArray, lps: IntArray, n: Int): List<Int> {
        val d = b.dim
        val out = ArrayList<Int>()
        repeat(n) {
            val seq = prompt.toList() + out
            val t = seq.size
            val emb = FloatArray(b.maxPositions * d)
            for (p in 0 until t) b.embed(seq[p], p, emb, p * d)
            for (lp in lps) {
                val h = b.blocks(emb, t)
                System.arraycopy(h, (lp - 1) * d, emb, lp * d, d)
            }
            val h = b.blocks(emb, t)
            val logits = b.lmHead(h.copyOfRange((t - 1) * d, t * d))
            out.add(LatentGenerator.argmax(logits))
        }
        return out
    }

    @Test fun greedyIsDeterministic() {
        val g = LatentGenerator(LatentToyBackend())
        val a = g.generate(ids, latents, greedy(12))
        val b = g.generate(ids, latents, greedy(12))
        assertEquals(a.generated, b.generated)
        assertEquals(a.steps.map { it.id }, b.steps.map { it.id })
        assertEquals(a.steps.map { it.prob }, b.steps.map { it.prob })
        val c = LatentGenerator(LatentToyBackend()).generate(ids, latents, greedy(12))
        assertEquals(a.generated, c.generated)
        // Sampling with the same seed is also reproducible.
        val sc = LatentGenerator.Config(maxNewTokens = 12, temperature = 1.0f, topK = 5, seed = 42L, eosId = -1)
        assertEquals(g.generate(ids, latents, sc).generated, g.generate(ids, latents, sc).generated)
    }

    @Test fun incrementalMatchesNaiveFullRerun() {
        val backend = LatentToyBackend()
        val inc = LatentGenerator(backend).generate(ids, latents, greedy(10))
        assertEquals(10, inc.generated.size)
        val ref = naiveGreedy(backend, ids, latents, 10)
        assertEquals(ref, inc.generated)
        // Positions advance one per step starting at the prompt length.
        assertEquals((0 until 10).map { ids.size + it }, inc.steps.map { it.position })
    }

    @Test fun stopReasons() {
        val g = LatentGenerator(LatentToyBackend())
        val full = g.generate(ids, latents, greedy(6))
        assertEquals(LatentGenerator.Stop.MAX_TOKENS, full.stop)
        assertEquals(6, full.generated.size)
        assertEquals(6, full.steps.size)

        val zero = g.generate(ids, latents, greedy(0))
        assertEquals(LatentGenerator.Stop.MAX_TOKENS, zero.stop)
        assertTrue(zero.generated.isEmpty())

        // Pick the first token that has not appeared before it; using it as EOS stops right there.
        val seq = full.generated
        val k = (1 until seq.size).firstOrNull { seq[it] !in seq.subList(0, it) } ?: 0
        val eos = g.generate(ids, latents, greedy(6, eos = seq[k]))
        assertEquals(LatentGenerator.Stop.EOS, eos.stop)
        assertEquals(seq.take(k), eos.generated)
        assertEquals(k + 1, eos.steps.size)
        assertEquals(seq[k], eos.steps.last().id)

        val cancelled = g.generate(ids, latents, greedy(6), cancelled = { true })
        assertEquals(LatentGenerator.Stop.CANCELLED, cancelled.stop)

        val rule = g.generate(ids, latents, greedy(6), stopRule = { it.size >= 2 })
        assertEquals(LatentGenerator.Stop.STOP_RULE, rule.stop)
        assertEquals(seq.take(2), rule.generated)
    }

    @Test fun scoreCandidatesAndShares() {
        val backend = LatentToyBackend()
        val g = LatentGenerator(backend)
        val cands = listOf(
            "a" to intArrayOf(3),
            "b" to intArrayOf(10),
            "c" to intArrayOf(5, 8),
            "d" to intArrayOf(14, 2, 6),
        )
        val scored = g.scoreCandidates(ids, latents, cands)
        assertEquals(cands.size, scored.size)
        for (s in scored.filter { it.tokens.size == 1 }) {
            assertEquals(s.firstLogProb, s.totalLogProb, 0.0)
        }
        for ((s, c) in scored.zip(cands)) {
            assertEquals(c.first, s.label)
            assertArrayEquals(c.second, s.tokens)
            assertEquals(s.perToken.sum(), s.totalLogProb, 1e-12)
            assertTrue(s.totalLogProb <= 0.0)
        }
        // firstLogProb is the readout at the answer slot: log-softmax of the first greedy step's logits.
        val first = g.generate(ids, latents, greedy(1)).steps.first()
        val readout = g.scoreCandidates(ids, latents, listOf("greedy" to intArrayOf(first.id))).single()
        assertEquals(ln(first.prob.toDouble()), readout.firstLogProb, 1e-4)
        assertEquals(readout.firstLogProb, readout.totalLogProb, 0.0)

        val shares = LatentGenerator.shares(scored)
        assertEquals(scored.size, shares.size)
        assertEquals(1.0, shares.sum(), 1e-9)
        assertTrue(shares.all { it in 0.0..1.0 })
        val top = scored.indices.maxByOrNull { scored[it].totalLogProb }!!
        assertEquals(top, shares.indices.maxByOrNull { shares[it] }!!)
        assertTrue(abs(shares.sum() - 1.0) < 1e-9)
    }
}
