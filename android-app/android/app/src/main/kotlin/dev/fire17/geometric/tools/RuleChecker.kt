package dev.fire17.geometric.tools

/**
 * Local symbolic checker for the curriculum's rule-chain format. Pure JVM.
 *
 * Handles sentences like:
 *   "Vorks are nurks." "Every vork is a bork." "Each vork is a zirk." "Nurks are not opaque."
 *   "Every hot fompus is a dempus."  (adjective-restricted subject)
 *   "Every thing that is both a frork and a nurk is not blue." / "Things that are both Xs and Ys are Z."
 *   "If a jurk is large then it is a merk."  (conditional on a property)
 *   "Sam is a vork."  "Sam is opaque."
 *   "Splorks are older than rerks."  (class relation, transitive)
 *   query: "True or false: Sam is (not) opaque." / "...: Max is older than Wren."
 *
 * Forward-chains to a fixpoint over (entity, predicate, polarity) facts. When both
 * P and not-P are derived, the conclusion from the more specific rule (more
 * conditions) wins; a tie is reported as a contradiction. Anything not derivable
 * is False under the closed-world assumption (noted in the trace).
 */
object RuleChecker {

    data class Verdict(val answer: String, val trace: List<String>, val parsed: Int, val skipped: List<String>)

    private data class Lit(val pred: String, val neg: Boolean) {
        override fun toString() = if (neg) "not $pred" else pred
    }

    private data class Why(val reason: String, val specificity: Int)

    private data class Implication(val conds: List<String>, val concl: Lit, val src: String)
    private data class Relation(val a: String, val rel: String, val b: String, val src: String)

    fun singular(w: String): String {
        val x = w.lowercase().trim()
        return when {
            x.endsWith("uses") && x.length > 5 -> x.dropLast(2)    // fompuses -> fompus
            x.endsWith("sses") -> x.dropLast(2)
            x.endsWith("ies") && x.length > 4 -> x.dropLast(3) + "y"
            x.endsWith("ches") || x.endsWith("shes") || x.endsWith("xes") -> x.dropLast(2)
            x.endsWith("s") && !x.endsWith("ss") && !x.endsWith("us") -> x.dropLast(1)
            else -> x
        }
    }

    private val reBoth = Regex("""^(?:every|each) thing that is both an? (\w+) and an? (\w+) is (not )?(?:an? )?(\w+)$""", RegexOption.IGNORE_CASE)
    private val reIfThen = Regex("""^if an? (\w+) is (\w+) then it is (not )?(?:an? )?(\w+)$""", RegexOption.IGNORE_CASE)
    private val reThingsBoth = Regex("""^things that are both (\w+) and (\w+) are (not )?(\w+)$""", RegexOption.IGNORE_CASE)
    private val reEvery = Regex("""^(?:every|each) (?:(\w+) )?(\w+) is (not )?(?:an? )?(\w+)$""", RegexOption.IGNORE_CASE)
    private val rePlural = Regex("""^(\w+) are (not )?(\w+)$""", RegexOption.IGNORE_CASE)
    private val reRelPlural = Regex("""^(\w+) are (\w+ than) (\w+)$""", RegexOption.IGNORE_CASE)
    private val reEntity = Regex("""^([A-Z]\w*) is (not )?(?:an? )?(\w+)$""")
    private val reEntityRel = Regex("""^([A-Z]\w*) is (\w+ than) ([A-Z]\w*)$""")
    private val reQuery = Regex("""^([A-Z]\w*) is (not )?(?:an? )?(.+)$""")

    fun check(text: String): Verdict {
        val skipped = mutableListOf<String>()
        val sentences = text.replace("\n", " ").split(Regex("(?<=[.?!])\\s+")).map { it.trim() }.filter { it.isNotEmpty() }
        var query: String? = null
        val rules = mutableListOf<Implication>()
        val relations = mutableListOf<Relation>()
        val facts = linkedMapOf<Pair<String, Lit>, Why>()
        var parsed = 0

        for (s in sentences) {
            val p = s.removeSuffix(".").removeSuffix("?").trim()
            val qi = p.lowercase().indexOf("true or false:")
            if (qi >= 0) { query = p.substring(qi + "true or false:".length).trim(); continue }
            var m = reBoth.matchEntire(p)
            if (m != null) {
                rules += Implication(listOf(singular(m.groupValues[1]), singular(m.groupValues[2])),
                    Lit(singular(m.groupValues[4]), m.groupValues[3].isNotBlank()), s)
                parsed++; continue
            }
            m = reIfThen.matchEntire(p)
            if (m != null) {
                rules += Implication(listOf(singular(m.groupValues[1]), m.groupValues[2].lowercase()),
                    Lit(singular(m.groupValues[4]), m.groupValues[3].isNotBlank()), s)
                parsed++; continue
            }
            m = reThingsBoth.matchEntire(p)
            if (m != null) {
                rules += Implication(listOf(singular(m.groupValues[1]), singular(m.groupValues[2])),
                    Lit(singular(m.groupValues[4]), m.groupValues[3].isNotBlank()), s)
                parsed++; continue
            }
            m = reEntityRel.matchEntire(p)
            if (m != null) {
                facts[m.groupValues[1].lowercase() to Lit("${m.groupValues[2].lowercase()} ${m.groupValues[3].lowercase()}", false)] = Why("given", 99)
                parsed++; continue
            }
            m = reEntity.matchEntire(p)
            if (m != null && m.groupValues[1].lowercase() !in setOf("every", "each")) {
                facts[m.groupValues[1].lowercase() to Lit(singular(m.groupValues[3]), m.groupValues[2].isNotBlank())] = Why("given", 99)
                parsed++; continue
            }
            m = reEvery.matchEntire(p)
            if (m != null) {
                val adj = m.groupValues[1].lowercase()
                val subj = singular(m.groupValues[2])
                rules += Implication(if (adj.isNotEmpty()) listOf(subj, adj) else listOf(subj),
                    Lit(singular(m.groupValues[4]), m.groupValues[3].isNotBlank()), s)
                parsed++; continue
            }
            m = reRelPlural.matchEntire(p)
            if (m != null) {
                relations += Relation(singular(m.groupValues[1]), m.groupValues[2].lowercase(), singular(m.groupValues[3]), s)
                parsed++; continue
            }
            m = rePlural.matchEntire(p)
            if (m != null) {
                rules += Implication(listOf(singular(m.groupValues[1])), Lit(singular(m.groupValues[3]), m.groupValues[2].isNotBlank()), s)
                parsed++; continue
            }
            skipped += s
        }

        // Class-level transitive closure of relations (a > b, b > c => a > c).
        var grew = true
        while (grew) {
            grew = false
            loop@ for (x in relations) for (y in relations) {
                if (x.rel == y.rel && x.b == y.a && x.a != y.b && relations.none { it.rel == x.rel && it.a == x.a && it.b == y.b }) {
                    relations += Relation(x.a, x.rel, y.b, "${x.src} + ${y.src}"); grew = true; break@loop
                }
            }
        }

        // Forward chaining to fixpoint (only positive memberships trigger rules).
        val entities = facts.keys.map { it.first }.toSet()
        var changed = true
        var guard = 0
        while (changed && guard++ < 500) {
            changed = false
            for (r in rules) for (e in entities) {
                if (r.conds.all { facts.containsKey(e to Lit(it, false)) }) {
                    val prev = facts[e to r.concl]
                    // New fact, or the same fact now backed by a MORE specific rule (needed for conflict resolution).
                    if (prev == null || prev.specificity < r.conds.size) {
                        facts[e to r.concl] = Why("${r.conds.joinToString(" & ")} ⇒ ${r.concl}   [${r.src}]", r.conds.size)
                        changed = true
                    }
                }
            }
            for (r in relations) for (x in entities) for (y in entities) {
                val key = x to Lit("${r.rel} $y", false)
                if (x != y && facts.containsKey(x to Lit(r.a, false)) && facts.containsKey(y to Lit(r.b, false)) && !facts.containsKey(key)) {
                    facts[key] = Why("$x is ${r.a}, $y is ${r.b}   [${r.src}]", 1); changed = true
                }
            }
        }

        val q = query ?: return Verdict("Unknown", listOf("no 'True or false:' question found"), parsed, skipped)
        val qm = reQuery.matchEntire(q.trim()) ?: return Verdict("Unknown", listOf("could not parse question: $q"), parsed, skipped)
        val ent = qm.groupValues[1].lowercase()
        val qneg = qm.groupValues[2].isNotBlank()
        val predRaw = qm.groupValues[3].trim().lowercase()
        val pred = if (predRaw.contains(" than ")) predRaw else singular(predRaw)

        val trace = facts.filter { it.key.first == ent }.map { (k, why) -> "${k.second}  ⟸  ${why.reason}" }.toMutableList()
        val pos = facts[ent to Lit(pred, false)]
        val neg = facts[ent to Lit(pred, true)]
        val holds: Boolean? = when {
            pos != null && neg == null -> true
            neg != null && pos == null -> false
            pos != null && neg != null -> when {
                pos.specificity > neg.specificity -> true.also { trace += "conflict: '$pred' wins (more specific rule)" }
                neg.specificity > pos.specificity -> false.also { trace += "conflict: 'not $pred' wins (more specific rule)" }
                else -> null
            }
            else -> false.also { trace += "'$pred' not derivable ⇒ false (closed-world assumption)" }
        }
        val ans = when (holds) {
            null -> "Unknown"
            else -> if (holds != qneg) "True" else "False"
        }
        return Verdict(ans, trace, parsed, skipped)
    }
}
