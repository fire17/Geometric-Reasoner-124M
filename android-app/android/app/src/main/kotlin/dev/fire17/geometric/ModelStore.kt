package dev.fire17.geometric

import android.content.Context
import dev.fire17.geometric.ml.Gpt2Tokenizer
import dev.fire17.geometric.ml.LatentGenerator
import dev.fire17.geometric.ml.OnnxReasoner
import java.io.File

/**
 * Loads tokenizer + model once. Model files ship in assets/model/ and are copied
 * to filesDir/model on first run (ONNX Runtime and mmap need real file paths).
 * A user can also drop newer files into filesDir/model; existing files with the
 * same size are not re-copied. Fully offline.
 */
object ModelStore {
    @Volatile private var reasoner: OnnxReasoner? = null
    @Volatile private var tokenizer: Gpt2Tokenizer? = null

    private val files = listOf("blocks_int8.onnx", "readout_int8.onnx", "tok_emb_f16.bin", "pos_emb_f32.bin")

    fun tokenizer(ctx: Context): Gpt2Tokenizer = tokenizer ?: synchronized(this) {
        tokenizer ?: Gpt2Tokenizer(
            ctx.assets.open("tokenizer/vocab.json").bufferedReader().readText(),
            ctx.assets.open("tokenizer/merges.txt").bufferedReader().readText(),
            ctx.assets.open("tokenizer/template.json").bufferedReader().readText(),
        ).also { tokenizer = it }
    }

    fun modelAvailable(ctx: Context): Boolean =
        runCatching { ctx.assets.list("model")?.toSet()?.containsAll(files) == true }.getOrDefault(false) ||
            files.all { File(ctx.filesDir, "model/$it").exists() }

    fun reasoner(ctx: Context, progress: (String) -> Unit = {}): OnnxReasoner = reasoner ?: synchronized(this) {
        reasoner ?: run {
            val dir = File(ctx.filesDir, "model").apply { mkdirs() }
            val bundled = runCatching { ctx.assets.list("model")?.toSet() ?: emptySet() }.getOrDefault(emptySet())
            for (f in files) {
                val target = File(dir, f)
                if (f !in bundled) {
                    require(target.exists()) { "model file missing: $f (not in assets nor ${dir.path})" }
                    continue
                }
                val size = runCatching { ctx.assets.openFd("model/$f").use { it.length } }.getOrDefault(-1L)
                if (target.exists() && (size < 0 || target.length() == size)) continue
                progress("Unpacking $f…")
                ctx.assets.open("model/$f").use { input -> target.outputStream().use { input.copyTo(it, 1 shl 20) } }
            }
            progress("Loading ONNX sessions…")
            OnnxReasoner(dir, tokenizer(ctx)).also { reasoner = it }
        }
    }

    @Volatile private var generator: LatentGenerator? = null

    /** Open generation + constrained choice over the same ONNX sessions as [reasoner]. */
    fun generator(ctx: Context, progress: (String) -> Unit = {}): LatentGenerator = generator ?: synchronized(this) {
        generator ?: LatentGenerator(reasoner(ctx, progress)).also { generator = it }
    }
}
