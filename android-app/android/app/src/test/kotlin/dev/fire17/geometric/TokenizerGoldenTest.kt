package dev.fire17.geometric

import dev.fire17.geometric.ml.Gpt2Tokenizer
import dev.fire17.geometric.ml.OnnxReasoner
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

/** Kotlin BPE + template must reproduce the upstream Python encoding token-for-token. */
class TokenizerGoldenTest {
    private fun asset(name: String) = File("src/main/assets/tokenizer/$name").readText()
    private fun resource(name: String) = javaClass.classLoader!!.getResource(name)!!.readText()

    private val tok by lazy { Gpt2Tokenizer(asset("vocab.json"), asset("merges.txt"), asset("template.json")) }

    @Test fun goldenTokens() {
        val golden = Json.parseToJsonElement(resource("golden_tokens.json")).jsonArray
        assertEquals(20, golden.size)
        for (g in golden) {
            val o = g.jsonObject
            val prompt = o["prompt"]!!.jsonPrimitive.content
            val ids = o["input_ids"]!!.jsonArray.map { it.jsonPrimitive.int }.toIntArray()
            val lpos = o["latent_positions"]!!.jsonArray.map { it.jsonPrimitive.int }.toIntArray()
            val apos = o["answer_position"]!!.jsonPrimitive.int
            val enc = tok.encodePrompt(prompt)
            assertArrayEquals("input_ids for: ${prompt.take(60)}", ids, enc.inputIds)
            assertArrayEquals("latent_positions for: ${prompt.take(60)}", lpos, enc.latentPositions)
            assertEquals("answer_position for: ${prompt.take(60)}", apos, enc.answerPosition)
        }
    }

    @Test fun specialIdsAndDecode() {
        val t = tok.template
        assertEquals(50257, t.startLatentId)
        assertEquals(50258, t.latentId)
        assertEquals(50259, t.endLatentId)
        assertEquals("True", tok.decode(listOf(t.trueId)))
        assertEquals("False", tok.decode(listOf(t.falseId)))
        val s = "Every vork is a bork. Émile's café 🙂"
        assertEquals(s, tok.decode(tok.encodeOrdinary(s)))
    }

    @Test fun halfToFloat() {
        assertEquals(1.0f, OnnxReasoner.halfToFloat(0x3C00.toShort()), 0f)
        assertEquals(-2.0f, OnnxReasoner.halfToFloat(0xC000.toShort()), 0f)
        assertEquals(0.0f, OnnxReasoner.halfToFloat(0), 0f)
        assertEquals(5.9604645E-8f, OnnxReasoner.halfToFloat(0x0001.toShort()), 0f)
        assertEquals(65504f, OnnxReasoner.halfToFloat(0x7BFF.toShort()), 0f)
    }
}
