package dev.fire17.geometric.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.nio.ShortBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp

/**
 * On-device port of holodiff.v5_chain_forward (K=4 latent passes + 1 readout).
 *
 * blocks_int8.onnx : inputs_embeds [1,T,768] + attention_mask [1,T] -> hidden [1,T,768] (blocks + ln_f)
 * readout_int8.onnx: hidden [1,768] -> logits [1,50260] (untied lm_head)
 * tok_emb_f16.bin  : token embedding table [50260,768] little-endian fp16 (mmapped)
 * pos_emb_f32.bin  : position embedding table [1024,768] fp32
 *
 * Mirrors tools/parity.py::OnnxReasoner.run exactly; parity.py is the numeric gate.
 */
class OnnxReasoner(modelDir: File, private val tok: Gpt2Tokenizer) : AutoCloseable, LatentBackend {
    private val env = OrtEnvironment.getEnvironment()
    private val blocks: OrtSession
    private val readout: OrtSession
    private val tokEmb: ShortBuffer
    private val posEmb: FloatBuffer
    private val d = 768

    data class TopToken(val id: Int, val text: String, val prob: Float)
    data class Result(
        val answer: String,
        val answerId: Int,
        val top5: List<TopToken>,
        val pTrue: Float,
        val pFalse: Float,
        val latencyMs: Long,
        val nTokens: Int,
    )

    init {
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(1, 4))
        }
        blocks = env.createSession(File(modelDir, "blocks_int8.onnx").absolutePath, opts)
        readout = env.createSession(File(modelDir, "readout_int8.onnx").absolutePath, opts)
        tokEmb = mmap(File(modelDir, "tok_emb_f16.bin")).asShortBuffer()
        posEmb = mmap(File(modelDir, "pos_emb_f32.bin")).asFloatBuffer()
    }

    private fun mmap(f: File): ByteBuffer =
        java.io.RandomAccessFile(f, "r").use { raf ->
            raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, raf.length()).order(ByteOrder.LITTLE_ENDIAN)
        }

    private fun runBlocks(emb: FloatArray, t: Int): FloatArray {
        val shape = longArrayOf(1, t.toLong(), d.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(emb), shape).use { e ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(LongArray(t) { 1L }), longArrayOf(1, t.toLong())).use { m ->
                blocks.run(mapOf("inputs_embeds" to e, "attention_mask" to m)).use { out ->
                    val buf = (out[0] as OnnxTensor).floatBuffer
                    val arr = FloatArray(buf.remaining()); buf.get(arr); return arr
                }
            }
        }
    }

    fun infer(question: String): Result {
        val start = System.nanoTime()
        val enc = tok.encodePrompt(question)
        val ids = enc.inputIds
        val t = ids.size
        // Pass-0 embeddings: token row (fp16 -> fp32) + position row.
        val emb = FloatArray(t * d)
        for (p in 0 until t) {
            val tokBase = ids[p] * d
            val posBase = p * d
            for (k in 0 until d) {
                emb[p * d + k] = halfToFloat(tokEmb.get(tokBase + k)) + posEmb.get(posBase + k)
            }
        }
        // K latent-update passes: slot lp_i <- hidden[lp_i - 1] of this pass (shifted prior-token feedback).
        for (lp in enc.latentPositions) {
            val h = runBlocks(emb, t)
            System.arraycopy(h, (lp - 1) * d, emb, lp * d, d)
        }
        // Readout pass, then lm_head at the answer position (" " slot).
        val h = runBlocks(emb, t)
        val hAns = h.copyOfRange(enc.answerPosition * d, (enc.answerPosition + 1) * d)
        val logits = OnnxTensor.createTensor(env, FloatBuffer.wrap(hAns), longArrayOf(1, d.toLong())).use { x ->
            readout.run(mapOf("hidden" to x)).use { out ->
                val buf = (out[0] as OnnxTensor).floatBuffer
                FloatArray(buf.remaining()).also { buf.get(it) }
            }
        }
        val probs = softmax(logits)
        val order = probs.indices.sortedByDescending { probs[it] }.take(5)
        val top5 = order.map { TopToken(it, tok.decode(listOf(it)), probs[it]) }
        val ms = (System.nanoTime() - start) / 1_000_000
        return Result(
            answer = top5[0].text.trim(),
            answerId = top5[0].id,
            top5 = top5,
            pTrue = probs[tok.template.trueId],
            pFalse = probs[tok.template.falseId],
            latencyMs = ms,
            nTokens = t,
        )
    }

    // ---- LatentBackend (open generation / constrained choice; see LatentGenerator) ----
    override val dim: Int get() = d
    override val maxPositions: Int get() = posEmb.capacity() / d

    override fun embed(tokenId: Int, position: Int, out: FloatArray, off: Int) {
        val tokBase = tokenId * d
        val posBase = position * d
        for (k in 0 until d) out[off + k] = halfToFloat(tokEmb.get(tokBase + k)) + posEmb.get(posBase + k)
    }

    /** emb may be larger than t*d (LatentGenerator preallocates maxPositions rows); only the first t rows are used. */
    override fun blocks(emb: FloatArray, t: Int): FloatArray =
        runBlocks(if (emb.size == t * d) emb else emb.copyOf(t * d), t)

    override fun lmHead(hidden: FloatArray): FloatArray =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(hidden), longArrayOf(1, d.toLong())).use { x ->
            readout.run(mapOf("hidden" to x)).use { out ->
                val buf = (out[0] as OnnxTensor).floatBuffer
                FloatArray(buf.remaining()).also { buf.get(it) }
            }
        }

    override fun close() {
        blocks.close(); readout.close()
    }

    companion object {
        fun softmax(x: FloatArray): FloatArray {
            var m = Float.NEGATIVE_INFINITY
            for (v in x) if (v > m) m = v
            var s = 0.0
            val out = FloatArray(x.size)
            for (i in x.indices) { val e = exp((x[i] - m).toDouble()); out[i] = e.toFloat(); s += e }
            for (i in out.indices) out[i] = (out[i] / s).toFloat()
            return out
        }

        /** IEEE 754 binary16 -> binary32 (handles subnormals/inf/nan). */
        fun halfToFloat(h: Short): Float {
            val bits = h.toInt() and 0xFFFF
            val sign = (bits ushr 15) and 1
            var exp = (bits ushr 10) and 0x1F
            var mant = bits and 0x3FF
            val f: Int = when {
                exp == 0 && mant == 0 -> sign shl 31
                exp == 0 -> {
                    while (mant and 0x400 == 0) { mant = mant shl 1; exp-- }
                    exp++; mant = mant and 0x3FF
                    (sign shl 31) or ((exp + 112) shl 23) or (mant shl 13)
                }
                exp == 31 -> (sign shl 31) or (0xFF shl 23) or (mant shl 13)
                else -> (sign shl 31) or ((exp + 112) shl 23) or (mant shl 13)
            }
            return java.lang.Float.intBitsToFloat(f)
        }
    }
}
