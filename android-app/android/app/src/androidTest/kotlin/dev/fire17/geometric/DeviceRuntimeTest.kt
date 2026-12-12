package dev.fire17.geometric

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import dev.fire17.geometric.ml.Gpt2Tokenizer
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Runs on a real Android runtime (emulator) to catch failures the desktop JVM cannot,
 * e.g. ICU regex differences (Pattern.UNICODE_CHARACTER_CLASS crash) or ONNX Runtime
 * native-library / asset-unpacking problems.
 */
@RunWith(AndroidJUnit4::class)
class DeviceRuntimeTest {
    private val target get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val testCtx get() = InstrumentationRegistry.getInstrumentation().context

    @Test fun tokenizerMatchesGoldenOnAndroidRuntime() {
        val tok: Gpt2Tokenizer = ModelStore.tokenizer(target)
        val golden = Json.parseToJsonElement(
            testCtx.assets.open("golden_tokens.json").bufferedReader().readText()
        ).jsonArray
        assertEquals(20, golden.size)
        for (g in golden) {
            val o = g.jsonObject
            val prompt = o["prompt"]!!.jsonPrimitive.content
            val enc = tok.encodePrompt(prompt)
            assertArrayEquals(
                "input_ids on Android for: ${prompt.take(60)}",
                o["input_ids"]!!.jsonArray.map { it.jsonPrimitive.int }.toIntArray(),
                enc.inputIds,
            )
            assertEquals(o["answer_position"]!!.jsonPrimitive.int, enc.answerPosition)
        }
    }

    @Test fun int8ModelAnswersOnePrompt() {
        assertTrue("this test APK must bundle the int8 model in assets/model", ModelStore.modelAvailable(target))
        val r = ModelStore.reasoner(target)
        val orig = r.infer(
            "Vorks are nurks. Nurks are opaque. Every vork is feisty. Every vork is a bork. Each vork is a zirk. " +
                "Borks are liquid. Zirks are dull. Sam is a vork. True or false: Sam is opaque."
        )
        val pert = r.infer(
            "Vorks are nurks. Nurks are not opaque. Every vork is feisty. Every vork is a bork. Each vork is a zirk. " +
                "Borks are liquid. Zirks are dull. Sam is a vork. True or false: Sam is opaque."
        )
        android.util.Log.i("DeviceRuntimeTest", "orig=${orig.answer} pT=${orig.pTrue} ${orig.latencyMs}ms; pert=${pert.answer} pF=${pert.pFalse} ${pert.latencyMs}ms")
        assertEquals("True", orig.answer)
        assertEquals("False", pert.answer)
    }
}
