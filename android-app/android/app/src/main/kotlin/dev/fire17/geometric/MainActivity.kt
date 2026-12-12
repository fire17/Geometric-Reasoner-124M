package dev.fire17.geometric

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.speech.RecognizerIntent
import android.speech.tts.TextToSpeech
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import dev.fire17.geometric.ml.OnnxReasoner
import dev.fire17.geometric.tools.RuleChecker
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.util.Locale

class MainActivity : ComponentActivity(), TextToSpeech.OnInitListener {
    private var tts: TextToSpeech? = null
    private var ttsReady by mutableStateOf(false)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        tts = TextToSpeech(this, this)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                Surface(Modifier.fillMaxSize()) { App(speak = { speak(it) }) }
            }
        }
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) { tts?.language = Locale.US; ttsReady = true }
    }

    fun speak(text: String) {
        if (ttsReady) tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "answer")
    }

    override fun onDestroy() { tts?.shutdown(); super.onDestroy() }
}

private const val SAMPLE =
    "Vorks are nurks. Nurks are opaque. Every vork is feisty. Every vork is a bork. Sam is a vork. True or false: Sam is opaque."

@Composable
fun App(speak: (String) -> Unit) {
    var tab by remember { mutableIntStateOf(0) }
    Column(Modifier.fillMaxSize().systemBarsPadding()) {
        TabRow(selectedTabIndex = tab) {
            listOf("Open Chat", "Chat", "Flip Lab", "Tools").forEachIndexed { i, t ->
                Tab(selected = tab == i, onClick = { tab = i }, text = { Text(t, maxLines = 1) })
            }
        }
        when (tab) {
            0 -> dev.fire17.geometric.chat.OpenChatScreen()
            1 -> ChatScreen(speak)
            2 -> FlipLabScreen()
            else -> ToolsScreen()
        }
    }
}

/** Runs the model off the main thread; returns null + error text on failure. */
suspend fun runModel(ctx: android.content.Context, prompt: String, status: (String) -> Unit): Pair<OnnxReasoner.Result?, String?> =
    withContext(Dispatchers.Default) {
        runCatching { ModelStore.reasoner(ctx) { msg -> status(msg) }.infer(prompt) }
            .fold({ it to null }, { null to (it.message ?: it.toString()) })
    }

@Composable
fun ChatScreen(speak: (String) -> Unit) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var input by remember { mutableStateOf(SAMPLE) }
    var status by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    val history = remember { mutableStateListOf<Triple<String, OnnxReasoner.Result?, RuleChecker.Verdict>>() }
    var autoSpeak by remember { mutableStateOf(true) }

    val speechLauncher = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
        val text = res.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
        if (!text.isNullOrBlank()) input = if (input.isBlank()) text else "$input $text"
    }
    val micPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) speechLauncher.launch(speechIntent()) else status = "Microphone permission denied"
    }

    fun ask() {
        val prompt = input.trim()
        if (prompt.isEmpty() || busy) return
        busy = true
        scope.launch {
            val (res, err) = runModel(ctx, prompt) { status = it }
            val verdict = withContext(Dispatchers.Default) { RuleChecker.check(prompt) }
            status = err ?: ""
            history.add(0, Triple(prompt, res, verdict))
            if (res != null && autoSpeak) speak("The model says ${res.answer}. The rule checker says ${verdict.answer}.")
            busy = false
        }
    }

    Column(Modifier.fillMaxSize().padding(12.dp)) {
        Text("Facts + question (end with \"True or false: …\")", style = MaterialTheme.typography.labelMedium)
        OutlinedTextField(value = input, onValueChange = { input = it }, modifier = Modifier.fillMaxWidth().heightIn(min = 120.dp))
        Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
            Button(onClick = ::ask, enabled = !busy) { Text(if (busy) "Thinking…" else "Ask") }
            Spacer(Modifier.width(8.dp))
            OutlinedButton(onClick = {
                if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                    speechLauncher.launch(speechIntent())
                } else micPermission.launch(Manifest.permission.RECORD_AUDIO)
            }) { Text("🎤 Speak") }
            Spacer(Modifier.width(8.dp))
            TextButton(onClick = { input = "" }) { Text("Clear") }
            Spacer(Modifier.weight(1f))
            Text("TTS", style = MaterialTheme.typography.labelSmall)
            Switch(checked = autoSpeak, onCheckedChange = { autoSpeak = it })
        }
        if (status.isNotEmpty()) Text(status, color = MaterialTheme.colorScheme.tertiary)
        if (!ModelStore.modelAvailable(ctx)) Text("No model bundled in this build (shell build). Use the CI APK with the int8 model.", color = Color(0xFFFFB74D))
        LazyColumn(Modifier.fillMaxSize()) {
            items(history) { (prompt, res, verdict) -> ResultCard(prompt, res, verdict, speak) }
        }
    }
}

fun speechIntent() = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
    putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
    putExtra(RecognizerIntent.EXTRA_LANGUAGE, "en-US")
    putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
    putExtra(RecognizerIntent.EXTRA_PROMPT, "Say facts, then: true or false, …")
}

@Composable
fun ResultCard(prompt: String, res: OnnxReasoner.Result?, verdict: RuleChecker.Verdict, speak: (String) -> Unit) {
    Card(Modifier.fillMaxWidth().padding(vertical = 6.dp)) {
        Column(Modifier.padding(12.dp)) {
            Text(prompt, style = MaterialTheme.typography.bodySmall, maxLines = 4)
            Spacer(Modifier.height(8.dp))
            if (res != null) {
                Row {
                    Text("Model: ", fontWeight = FontWeight.Bold)
                    Text(res.answer, fontWeight = FontWeight.Bold, color = Color(0xFF81C784))
                    Spacer(Modifier.weight(1f))
                    Text("${res.latencyMs} ms · ${res.nTokens} tok", style = MaterialTheme.typography.labelSmall)
                }
                Text("P(True)=%.3f  P(False)=%.3f".format(res.pTrue, res.pFalse), style = MaterialTheme.typography.labelSmall)
                res.top5.forEach { t ->
                    Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
                        Text("%-10s".format("'${t.text}'"), fontFamily = FontFamily.Monospace, modifier = Modifier.width(110.dp))
                        LinearProgressIndicator(progress = { t.prob }, modifier = Modifier.weight(1f).height(6.dp))
                        Text(" %.3f".format(t.prob), fontFamily = FontFamily.Monospace)
                    }
                }
            } else Text("Model unavailable for this prompt.", color = MaterialTheme.colorScheme.error)
            Spacer(Modifier.height(6.dp))
            val agree = res != null && res.answer == verdict.answer
            Text(
                "Rule checker: ${verdict.answer}" + if (res != null) (if (agree) "  ✓ agrees" else "  ≠ disagrees") else "",
                color = if (agree) Color(0xFF81C784) else Color(0xFFFFB74D),
            )
            TextButton(onClick = { speak("Model: ${res?.answer ?: "none"}. Checker: ${verdict.answer}.") }) { Text("🔊 Read aloud") }
        }
    }
}

data class BenchPair(
    val id: String, val level: String, val family: String, val role: String,
    val origPrompt: String, val origAnswer: String, val pertPrompt: String, val pertAnswer: String,
    val before: String, val after: String,
)

fun loadPairs(ctx: android.content.Context): List<BenchPair> = runCatching {
    Json.parseToJsonElement(ctx.assets.open("pairs.json").bufferedReader().readText()).jsonArray.map { e ->
        val o = e.jsonObject
        fun s(k: String) = o[k]?.jsonPrimitive?.content ?: ""
        val orig = o["original"]!!.jsonObject; val pert = o["perturbed"]!!.jsonObject
        BenchPair(
            s("pair_id"), s("level"), s("family"), s("role"),
            orig["prompt"]!!.jsonPrimitive.content, orig["answer"]!!.jsonPrimitive.content,
            pert["prompt"]!!.jsonPrimitive.content, pert["answer"]!!.jsonPrimitive.content,
            s("changed_before"), s("changed_after"),
        )
    }
}.getOrDefault(emptyList())

@Composable
fun FlipLabScreen() {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val pairs = remember { loadPairs(ctx) }
    var idx by remember { mutableIntStateOf(0) }
    var status by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var o by remember { mutableStateOf<OnnxReasoner.Result?>(null) }
    var p by remember { mutableStateOf<OnnxReasoner.Result?>(null) }
    var tally by remember { mutableStateOf(Pair(0, 0)) }
    if (pairs.isEmpty()) { Text("No pairs.json in assets", Modifier.padding(16.dp)); return }
    val pair = pairs[idx]

    Column(Modifier.fillMaxSize().padding(12.dp).verticalScroll(rememberScrollState())) {
        Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
            OutlinedButton(onClick = { idx = (idx - 1 + pairs.size) % pairs.size; o = null; p = null }) { Text("◀") }
            Text("  ${idx + 1}/${pairs.size}  ${pair.level} · ${pair.family} · ${pair.role}  ", Modifier.weight(1f))
            OutlinedButton(onClick = { idx = (idx + 1) % pairs.size; o = null; p = null }) { Text("▶") }
        }
        OutlinedButton(onClick = { idx = (0 until pairs.size).random(); o = null; p = null }) { Text("🎲 Random pair") }
        Text("Change: \"${pair.before}\" → \"${pair.after}\"", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.tertiary)
        Spacer(Modifier.height(6.dp))
        Text("Original (gold ${pair.origAnswer})", fontWeight = FontWeight.Bold)
        Text(pair.origPrompt, style = MaterialTheme.typography.bodySmall)
        Spacer(Modifier.height(6.dp))
        Text("Perturbed (gold ${pair.pertAnswer})", fontWeight = FontWeight.Bold)
        Text(pair.pertPrompt, style = MaterialTheme.typography.bodySmall)
        Spacer(Modifier.height(8.dp))
        Button(enabled = !busy, onClick = {
            busy = true
            scope.launch {
                val (a, e1) = runModel(ctx, pair.origPrompt) { status = it }
                val (b, e2) = runModel(ctx, pair.pertPrompt) { status = it }
                o = a; p = b; status = e1 ?: e2 ?: ""
                if (a != null && b != null) {
                    val strict = a.answer == pair.origAnswer && b.answer == pair.pertAnswer
                    tally = Pair(tally.first + if (strict) 1 else 0, tally.second + 1)
                }
                busy = false
            }
        }) { Text(if (busy) "Running both…" else "Run original + perturbed") }
        if (status.isNotEmpty()) Text(status)
        val a = o; val b = p
        if (a != null && b != null) {
            val flipped = a.answer != b.answer
            val strict = a.answer == pair.origAnswer && b.answer == pair.pertAnswer
            Spacer(Modifier.height(8.dp))
            Text("Original → ${a.answer}  (${a.latencyMs} ms)")
            Text("Perturbed → ${b.answer}  (${b.latencyMs} ms)")
            Text(
                when {
                    strict -> "✅ STRICT FLIP — both answers correct"
                    flipped -> "↔ flipped, but not both correct"
                    else -> "✗ did not flip"
                },
                fontWeight = FontWeight.Bold,
                color = if (strict) Color(0xFF81C784) else Color(0xFFE57373),
            )
        }
        Text("Session strict flips: ${tally.first}/${tally.second}", style = MaterialTheme.typography.labelMedium)
    }
}

@Composable
fun ToolsScreen() {
    var input by remember { mutableStateOf(SAMPLE) }
    var verdict by remember { mutableStateOf<RuleChecker.Verdict?>(null) }
    Column(Modifier.fillMaxSize().padding(12.dp).verticalScroll(rememberScrollState())) {
        Text("Symbolic rule-chain checker (offline, no model)", fontWeight = FontWeight.Bold)
        Text("Understands: \"X are Y\", \"Every/Each X is (not) a Y\", \"X are not Y\", \"Every thing that is both a X and a Y is Z\", \"Xs are older than Ys\", \"Name is a X\", and \"True or false: Name is (not) P\".", style = MaterialTheme.typography.bodySmall)
        OutlinedTextField(value = input, onValueChange = { input = it }, modifier = Modifier.fillMaxWidth().heightIn(min = 120.dp))
        Button(onClick = { verdict = RuleChecker.check(input) }) { Text("Forward-chain") }
        verdict?.let { v ->
            Text("Answer: ${v.answer}", fontWeight = FontWeight.Bold)
            Text("Parsed ${v.parsed} sentences; skipped ${v.skipped.size}", style = MaterialTheme.typography.labelSmall)
            v.skipped.forEach { Text("  skipped: $it", style = MaterialTheme.typography.labelSmall, color = Color(0xFFFFB74D)) }
            Spacer(Modifier.height(6.dp))
            Text("Derivation:", fontWeight = FontWeight.Bold)
            v.trace.forEach { Text("• $it", fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.bodySmall) }
        }
    }
}
