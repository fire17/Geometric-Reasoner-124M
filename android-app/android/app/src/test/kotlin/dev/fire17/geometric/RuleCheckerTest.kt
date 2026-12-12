package dev.fire17.geometric

import dev.fire17.geometric.tools.RuleChecker
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RuleCheckerTest {
    @Test fun simpleChain() {
        val v = RuleChecker.check("Vorks are nurks. Nurks are opaque. Sam is a vork. True or false: Sam is opaque.")
        assertEquals("True", v.answer)
        val n = RuleChecker.check("Vorks are nurks. Nurks are not opaque. Sam is a vork. True or false: Sam is opaque.")
        assertEquals("False", n.answer)
    }

    @Test fun negatedQuery() {
        val v = RuleChecker.check("Every rorf is a lome. Lomes are not wooden. Sally is a rorf. True or false: Sally is not wooden.")
        assertEquals("True", v.answer)
    }

    @Test fun intersectionAndAdjective() {
        val v = RuleChecker.check(
            "Each kurk is a mark. Every mark is a frork. Purks are horks. Every thing that is both a frork and a hork is blue. " +
                "Alex is a kurk. Alex is a purk. True or false: Alex is blue."
        )
        assertEquals("True", v.answer)
        val a = RuleChecker.check("Every fompus is hot. Every hot fompus is a dempus. Dempuses are not small. Fae is a fompus. True or false: Fae is small.")
        assertEquals("False", a.answer)
    }

    @Test fun ifThenAndThingsBoth() {
        val v = RuleChecker.check("Every jurk is large. If a jurk is large then it is a merk. Each merk is a furk. Every furk is angry. Sam is a jurk. True or false: Sam is angry.")
        assertEquals("True", v.answer)
        val w = RuleChecker.check("Every sirk is a sork. Sorks are opaque. Every hork is a vork. Vorks are not opaque. Things that are both sorks and vorks are not opaque. Sally is a sirk. Sally is a hork. True or false: Sally is opaque.")
        assertEquals("False", w.answer)
    }

    @Test fun relational() {
        val v = RuleChecker.check(
            "Impuses are heavier than vimpuses. Yimpuses are heavier than impuses. Polly is a yimpus. Alex is a vimpus. " +
                "True or false: Polly is heavier than Alex."
        )
        assertEquals("True", v.answer)
    }

    /** Coverage on the bundled benchmark sample: report accuracy, require a high floor. */
    @Test fun benchmarkSample() {
        val text = javaClass.classLoader!!.getResource("pairs.json")!!.readText()
        val pairs = Json.parseToJsonElement(text).jsonArray
        var total = 0; var correct = 0
        val misses = mutableListOf<String>()
        for (p in pairs) for (side in listOf("original", "perturbed")) {
            val o = p.jsonObject[side]!!.jsonObject
            val prompt = o["prompt"]!!.jsonPrimitive.content
            val gold = o["answer"]!!.jsonPrimitive.content
            val got = RuleChecker.check(prompt).answer
            total++
            if (got == gold) correct++ else if (misses.size < 8) misses += "[$gold vs $got] $prompt"
        }
        val acc = correct.toDouble() / total
        println("RuleChecker benchmark-sample accuracy: $correct/$total = ${"%.3f".format(acc)}")
        misses.forEach { println("  miss: $it") }
        assertTrue("accuracy $acc below floor", acc >= 0.85)
    }
}
