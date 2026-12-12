package dev.fire17.geometric.chat

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshots.SnapshotStateList
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

private val DEFAULT_BACKGROUND = Color(0xFF1E1E2E)

/** Maps a ToolParser color name (case-insensitive) to a Compose Color, or null if unknown. */
fun colorFor(name: String): Color? = when (name.trim().lowercase()) {
    "red" -> Color(0xFFE53935)
    "green" -> Color(0xFF43A047)
    "blue" -> Color(0xFF1E88E5)
    "yellow" -> Color(0xFFFDD835)
    "purple" -> Color(0xFF8E24AA)
    "orange" -> Color(0xFFFB8C00)
    "pink" -> Color(0xFFEC407A)
    "black" -> Color(0xFF000000)
    "white" -> Color(0xFFFFFFFF)
    else -> null
}

/** Compose state holder for the tool-driven stage. */
class StageState {
    var text: String by mutableStateOf("")
    var emoji: String by mutableStateOf("")
    var background: Color by mutableStateOf(DEFAULT_BACKGROUND)
    val log: SnapshotStateList<String> = mutableStateListOf()

    /**
     * Applies a VALID call to the stage and returns a one-line log entry (also appended to [log]).
     * An invalid call applies nothing and logs "✗ <raw> — <error>".
     */
    fun execute(call: ToolCall, vibrate: () -> Unit): String {
        val entry = if (!call.valid) {
            "✗ ${call.raw} — ${call.error ?: "invalid tool call"}"
        } else {
            when (call.name) {
                "show_text" -> {
                    text = call.arg
                    "✓ show_text ${call.arg}"
                }
                "show_emoji" -> {
                    emoji = call.arg
                    "✓ show_emoji ${call.arg}"
                }
                "set_color" -> {
                    val c = colorFor(call.arg)
                    if (c != null) {
                        background = c
                        "✓ set_color ${call.arg.trim().lowercase()}"
                    } else {
                        "✗ ${call.raw} — unknown color '${call.arg}'"
                    }
                }
                "vibrate" -> {
                    vibrate()
                    if (call.arg.isBlank()) "✓ vibrate" else "✓ vibrate ${call.arg}"
                }
                else -> "✗ ${call.raw} — unknown tool '${call.name}'"
            }
        }
        log.add(entry)
        return entry
    }

    fun reset() {
        text = ""
        emoji = ""
        background = DEFAULT_BACKGROUND
        log.clear()
    }
}

@Composable
fun Stage(state: StageState, modifier: Modifier = Modifier) {
    val bg by animateColorAsState(
        targetValue = state.background,
        animationSpec = tween(durationMillis = 400),
        label = "stageBackground",
    )
    val fg = if (state.background.luminance() > 0.5f) Color(0xFF111111) else Color(0xFFF5F5F5)
    val empty = state.text.isEmpty() && state.emoji.isEmpty()

    Box(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(min = 160.dp)
            .clip(RoundedCornerShape(20.dp))
            .background(bg)
            .padding(16.dp),
        contentAlignment = Alignment.Center,
    ) {
        if (empty) {
            Text(
                text = "stage — tools the model called",
                color = fg.copy(alpha = 0.6f),
                style = MaterialTheme.typography.bodySmall,
                textAlign = TextAlign.Center,
            )
        } else {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                if (state.emoji.isNotEmpty()) {
                    Text(
                        text = state.emoji,
                        fontSize = 64.sp,
                        textAlign = TextAlign.Center,
                    )
                }
                if (state.text.isNotEmpty()) {
                    Text(
                        text = state.text,
                        color = fg,
                        fontSize = 28.sp,
                        lineHeight = 34.sp,
                        fontWeight = FontWeight.SemiBold,
                        textAlign = TextAlign.Center,
                    )
                }
            }
        }
    }
}
