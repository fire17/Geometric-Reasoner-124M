package dev.fire17.geometric.chat

/** One parsed `<tool>name arg</tool>` span from model output. */
data class ToolCall(
    val name: String,
    val arg: String,
    val valid: Boolean,
    val raw: String,
    val error: String?,
)

/**
 * Lenient parser for the tiny tool-call grammar the chat model emits:
 * `<tool>NAME ARG</tool>`. Tag and tool name are case-insensitive, spaces inside the
 * angle brackets are tolerated ("< tool >", "</ tool >"), surrounding quotes on the arg
 * are stripped, and an unterminated trailing `<tool>...` span is still returned.
 * Pure Kotlin; the regex uses no flags (Android ICU rejects some of them).
 */
object ToolParser {
    val TOOLS: List<String> = listOf("show_text", "show_emoji", "set_color", "vibrate")
    val COLORS: List<String> = listOf("red", "green", "blue", "yellow", "purple", "orange", "pink", "black", "white")
    val EMOJIS: List<String> = listOf("🎉", "😀", "😢", "🔥", "❤️", "👍", "🤔", "⭐")

    private const val OPEN = "<\\s*[Tt][Oo][Oo][Ll]\\s*>"
    private const val CLOSE = "<\\s*/\\s*[Tt][Oo][Oo][Ll]\\s*>"

    // Body runs lazily until a closing tag, the next opening tag (unterminated call
    // followed by another call), or end of input (unterminated trailing call).
    private val SPAN = Regex("$OPEN([\\s\\S]*?)(?:$CLOSE|(?=$OPEN)|\\z)")
    private val WS = Regex("\\s+")
    private val QUOTE_PAIRS = listOf('"' to '"', '\'' to '\'', '`' to '`', '“' to '”', '‘' to '’')

    fun parse(text: String): List<ToolCall> {
        val out = ArrayList<ToolCall>()
        for (m in SPAN.findAll(text)) {
            val raw = m.value
            if (raw.isEmpty()) continue
            out += build(m.groupValues[1], raw)
        }
        return out
    }

    private fun build(body: String, raw: String): ToolCall {
        val trimmed = body.trim()
        if (trimmed.isEmpty()) {
            return ToolCall("", "", false, raw, "empty tool call")
        }
        val parts = trimmed.split(WS, limit = 2)
        val name = parts[0].trimEnd(':', ',').lowercase()
        val arg = stripQuotes(if (parts.size > 1) parts[1].trim() else "")

        val error: String? = when {
            name !in TOOLS -> "unknown tool '$name' (expected one of ${TOOLS.joinToString(", ")})"
            name != "vibrate" && arg.isBlank() -> "$name needs an argument"
            name == "set_color" && arg.lowercase() !in COLORS ->
                "unknown color '$arg' (expected one of ${COLORS.joinToString(", ")})"
            else -> null
        }
        return ToolCall(name, arg, error == null, raw, error)
    }

    private fun stripQuotes(s: String): String {
        var r = s
        var changed = true
        while (changed && r.length >= 2) {
            changed = false
            for ((open, close) in QUOTE_PAIRS) {
                if (r.first() == open && r.last() == close) {
                    r = r.substring(1, r.length - 1).trim()
                    changed = true
                    break
                }
            }
        }
        return r
    }
}
