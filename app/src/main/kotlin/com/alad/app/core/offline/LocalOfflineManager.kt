package com.alad.app.core.offline

import android.content.Context
import android.util.Log
import com.google.mlkit.common.model.DownloadConditions
import com.google.mlkit.nl.translate.TranslateLanguage
import com.google.mlkit.nl.translate.Translation
import com.google.mlkit.nl.translate.Translator
import com.google.mlkit.nl.translate.TranslatorOptions
import kotlinx.coroutines.*
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.zip.ZipInputStream

class LocalOfflineManager(private val client: OkHttpClient) {
    var onTextMessageReceived: ((String) -> Unit)? = null
    var onSourceTextReceived: ((String) -> Unit)? = null
    var onTurnComplete: (() -> Unit)? = null
    var onStatusChanged: ((String) -> Unit)? = null

    private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    private val sttDispatcher = Executors.newSingleThreadExecutor().asCoroutineDispatcher()

    private var voskModel: Model? = null
    private var recognizer: Recognizer? = null
    private var translator: Translator? = null
    @Volatile private var isReady = false

    companion object {
        private const val TAG = "LocalOfflineManager"
        private const val VOSK_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
        private const val MODEL_DIR_NAME = "vosk-model-en"

        fun getModelDir(context: Context): File = File(context.filesDir, MODEL_DIR_NAME)

        fun isVoskModelDownloaded(context: Context): Boolean {
            val dir = getModelDir(context)
            return dir.exists() && File(dir, "am").exists() && File(dir, "conf").exists()
        }

        suspend fun downloadVoskModel(
            context: Context,
            client: OkHttpClient,
            onProgress: (Int) -> Unit
        ): Result<Unit> = withContext(Dispatchers.IO) {
            try {
                if (isVoskModelDownloaded(context)) {
                    onProgress(100)
                    return@withContext Result.success(Unit)
                }

                val request = Request.Builder().url(VOSK_MODEL_URL).build()
                val response = client.newCall(request).execute()
                if (!response.isSuccessful) {
                    return@withContext Result.failure(Exception("HTTP ${response.code}"))
                }

                val body = response.body ?: return@withContext Result.failure(Exception("Empty body"))
                val totalBytes = body.contentLength()
                val zipFile = File(context.cacheDir, "vosk_model.zip")

                body.byteStream().use { input ->
                    FileOutputStream(zipFile).use { output ->
                        val buffer = ByteArray(16384)
                        var downloaded = 0L
                        var read: Int
                        while (input.read(buffer).also { read = it } != -1) {
                            output.write(buffer, 0, read)
                            downloaded += read
                            if (totalBytes > 0) {
                                onProgress(((downloaded * 100) / totalBytes).toInt().coerceIn(0, 99))
                            }
                        }
                    }
                }

                val targetDir = getModelDir(context)
                if (targetDir.exists()) targetDir.deleteRecursively()
                targetDir.mkdirs()

                ZipInputStream(BufferedInputStream(zipFile.inputStream())).use { zis ->
                    var entry = zis.nextEntry
                    while (entry != null) {
                        val parts = entry.name.split("/", limit = 2)
                        val relName = if (parts.size > 1) parts[1] else parts[0]
                        if (relName.isNotEmpty()) {
                            val outFile = File(targetDir, relName)
                            if (outFile.canonicalPath.startsWith(targetDir.canonicalPath)) {
                                if (entry.isDirectory) {
                                    outFile.mkdirs()
                                } else {
                                    outFile.parentFile?.mkdirs()
                                    FileOutputStream(outFile).use { fos ->
                                        zis.copyTo(fos)
                                    }
                                }
                            }
                        }
                        zis.closeEntry()
                        entry = zis.nextEntry
                    }
                }
                zipFile.delete()
                onProgress(100)
                Result.success(Unit)
            } catch (e: Exception) {
                Log.e(TAG, "Failed downloading Vosk model", e)
                Result.failure(e)
            }
        }
    }

    fun start(context: Context, targetLang: String) {
        scope.launch {
            try {
                isReady = false
                if (!isVoskModelDownloaded(context)) {
                    onStatusChanged?.invoke("Downloading Offline Model...")
                    val dlRes = downloadVoskModel(context, client) { pct ->
                        onStatusChanged?.invoke("Downloading Model: $pct%")
                    }
                    if (dlRes.isFailure) {
                        onStatusChanged?.invoke("Error: Offline model download failed")
                        return@launch
                    }
                }

                onStatusChanged?.invoke("Loading Offline Engine...")
                val targetCode = TranslateLanguage.fromLanguageTag(targetLang.split("-")[0])
                    ?: TranslateLanguage.ARABIC

                val options = TranslatorOptions.Builder()
                    .setSourceLanguage(TranslateLanguage.ENGLISH)
                    .setTargetLanguage(targetCode)
                    .build()
                val mlTranslator = Translation.getClient(options)
                translator = mlTranslator

                val conditions = DownloadConditions.Builder().build()
                val task = mlTranslator.downloadModelIfNeeded(conditions)
                while (!task.isComplete) {
                    delay(100)
                }
                if (!task.isSuccessful) {
                    onStatusChanged?.invoke("Error: Offline translation pack failed")
                    return@launch
                }

                withContext(sttDispatcher) {
                    val model = Model(getModelDir(context).absolutePath)
                    voskModel = model
                    recognizer = Recognizer(model, 16000.0f)
                }

                isReady = true
                onStatusChanged?.invoke("Offline Ready")
            } catch (e: Exception) {
                Log.e(TAG, "Error starting offline engine", e)
                onStatusChanged?.invoke("Error: ${e.message}")
            }
        }
    }

    fun feedAudio(pcmData: ByteArray) {
        if (!isReady) return
        scope.launch(sttDispatcher) {
            val rec = recognizer ?: return@launch
            try {
                if (rec.acceptWaveForm(pcmData, pcmData.size)) {
                    val resultJson = rec.result
                    val text = JSONObject(resultJson).optString("text", "").trim()
                    if (text.isNotEmpty()) {
                        onSourceTextReceived?.invoke(text)
                        translateOffline(text)
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Vosk recognition error", e)
            }
        }
    }

    private fun translateOffline(text: String) {
        val tr = translator ?: return
        tr.translate(text)
            .addOnSuccessListener { translated ->
                val clean = translated.trim()
                if (clean.isNotEmpty()) {
                    onTextMessageReceived?.invoke(clean)
                    onTurnComplete?.invoke()
                }
            }
            .addOnFailureListener { e ->
                Log.e(TAG, "ML Kit translation error", e)
            }
    }

    fun stop() {
        isReady = false
        scope.launch(sttDispatcher) {
            try {
                recognizer?.close()
                voskModel?.close()
            } catch (e: Exception) {
                Log.w(TAG, "Error closing Vosk", e)
            }
            recognizer = null
            voskModel = null
        }
        try {
            translator?.close()
        } catch (_: Exception) {
        }
        translator = null
        scope.cancel()
        sttDispatcher.close()
        onStatusChanged?.invoke("Disconnected")
    }
}
