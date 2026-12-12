package dev.fire17.geometric.ml

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.util.regex.Pattern

/**
 * Exact GPT-2 byte-level BPE (tiktoken "gpt2" encode_ordinary) + the Coconut
 * special tokens and the V5 Phase-3 inference layout from
 * holodiff.v5_phase3_data.encode_v5_phase3_sequence.
 *
 * Pure JVM (no Android APIs) so it is unit-tested against golden_tokens.json.
 */
class Gpt2Tokenizer(
    vocabJson: String,
    mergesTxt: String,
    templateJson: String,
) {
    private val encoder: Map<String, Int>
    private val decoder: Map<Int, String>
    private val bpeRanks: Map<Pair<String, String>, Int>
    private val byteEncoder: Map<Int, Char> = bytesToUnicode()
    private val byteDecoder: Map<Char, Int> = byteEncoder.entries.associate { (k, v) -> v to k }
    private val pattern: Pattern
    private val cache = HashMap<String, List<String>>()

    val template: Template

    data class Template(
        val eosId: Int,
        val startLatentId: Int,
        val latentId: Int,
        val endLatentId: Int,
        val hashId: Int,
        val spaceId: Int,
        val trueId: Int,
        val falseId: Int,
        val nLatent: Int,
        val maxTotalLen: Int,
    )

    data class Encoded(
        val inputIds: IntArray,
        val latentPositions: IntArray,
        val answerPosition: Int,
    )

    init {
        val json = Json { ignoreUnknownKeys = true }
        encoder = json.parseToJsonElement(vocabJson).jsonObject.mapValues { it.value.jsonPrimitive.int }
        decoder = encoder.entries.associate { (k, v) -> v to k }
        val ranks = HashMap<Pair<String, String>, Int>(60000)
        var rank = 0
        for (line in mergesTxt.lineSequence()) {
            if (line.isEmpty() || line.startsWith("#version")) continue
            val sp = line.indexOf(' ')
            ranks[line.substring(0, sp) to line.substring(sp + 1)] = rank++
        }
        bpeRanks = ranks
        val t = json.parseToJsonElement(templateJson).jsonObject
        fun i(k: String) = t[k]!!.jsonPrimitive.int
        template = Template(
            eosId = i("eos_id"), startLatentId = i("start_latent_id"), latentId = i("latent_id"),
            endLatentId = i("end_latent_id"), hashId = i("hash_id"), spaceId = i("space_id"),
            trueId = i("true_id"), falseId = i("false_id"), nLatent = i("n_latent"),
            maxTotalLen = i("max_total_len"),
        )
        // tiktoken's gpt2 pat_str. On the desktop JVM, UNICODE_CHARACTER_CLASS makes \s match like
        // Python `regex`. Android's ICU engine rejects that flag ("UNICODE_CHARACTER_CLASS flag not
        // supported") but its \s / \p{L} / \p{N} are Unicode-aware by default, so compile without it there.
        val pat = t["pretokenize_regex"]!!.jsonPrimitive.content
        pattern = try {
            Pattern.compile(pat, Pattern.UNICODE_CHARACTER_CLASS)
        } catch (e: IllegalArgumentException) {
            Pattern.compile(pat)
        }
    }

    /** tiktoken encode_ordinary: specials are NOT recognised in user text. */
    fun encodeOrdinary(text: String): List<Int> {
        val out = ArrayList<Int>()
        val m = pattern.matcher(text)
        while (m.find()) {
            val piece = m.group()
            val bytes = piece.toByteArray(Charsets.UTF_8)
            val sb = StringBuilder(bytes.size)
            for (b in bytes) sb.append(byteEncoder[b.toInt() and 0xFF])
            for (tok in bpe(sb.toString())) {
                out.add(encoder[tok] ?: error("token not in vocab: $tok"))
            }
        }
        return out
    }

    private fun bpe(word: String): List<String> {
        cache[word]?.let { return it }
        var parts: MutableList<String> = word.map { it.toString() }.toMutableList()
        while (parts.size > 1) {
            var best = Int.MAX_VALUE
            var bestI = -1
            for (i in 0 until parts.size - 1) {
                val r = bpeRanks[parts[i] to parts[i + 1]] ?: continue
                if (r < best) { best = r; bestI = i }
            }
            if (bestI < 0) break
            val merged = parts[bestI] + parts[bestI + 1]
            parts = (parts.subList(0, bestI) + merged + parts.subList(bestI + 2, parts.size)).toMutableList()
        }
        if (cache.size < 20000) cache[word] = parts
        return parts
    }

    fun decode(ids: List<Int>): String {
        val t = template
        val sb = StringBuilder()
        val pending = ArrayList<Byte>()
        fun flush() {
            if (pending.isNotEmpty()) { sb.append(String(pending.toByteArray(), Charsets.UTF_8)); pending.clear() }
        }
        for (id in ids) {
            val special = when (id) {
                t.startLatentId -> "<|start-latent|>"
                t.latentId -> "<|latent|>"
                t.endLatentId -> "<|end-latent|>"
                else -> null
            }
            if (special != null) { flush(); sb.append(special); continue }
            val s = decoder[id] ?: continue
            for (c in s) pending.add((byteDecoder[c] ?: 0).toByte())
        }
        flush()
        return sb.toString()
    }

    /** encode_v5_phase3_sequence(question, answer=None, response=None, max_total_len=1024). */
    fun encodePrompt(question: String): Encoded {
        val t = template
        var q = encodeOrdinary(question + "\n")
        val overhead = 1 + t.nLatent + 1 + 2
        val maxQ = t.maxTotalLen - overhead
        if (q.size > maxQ) q = q.subList(0, maxQ)
        val ids = ArrayList<Int>(q.size + overhead)
        ids.addAll(q)
        ids.add(t.startLatentId)
        repeat(t.nLatent) { ids.add(t.latentId) }
        ids.add(t.endLatentId)
        ids.add(t.hashId)
        ids.add(t.spaceId)
        val lpos = IntArray(t.nLatent) { q.size + 1 + it }
        return Encoded(ids.toIntArray(), lpos, ids.size - 1)
    }

    companion object {
        fun bytesToUnicode(): Map<Int, Char> {
            val bs = ArrayList<Int>()
            bs.addAll('!'.code..'~'.code); bs.addAll('¡'.code..'¬'.code); bs.addAll('®'.code..'ÿ'.code)
            val cs = ArrayList(bs)
            var n = 0
            for (b in 0 until 256) if (b !in bs) { bs.add(b); cs.add(256 + n); n++ }
            return bs.indices.associate { bs[it] to cs[it].toChar() }
        }
    }
}
