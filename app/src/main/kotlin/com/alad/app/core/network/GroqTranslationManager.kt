package com.alad.app.core.network

import android.util.Log
import com.alad.app.core.audio.AudioUtils
import kotlinx.coroutines.*
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class GroqTranslationManager(private val client: OkHttpClient) {
    var onTextMessageReceived: ((String) -> Unit)? = null
    var onSourceTextReceived: ((String) -> Unit)? = null
    var onTurnComplete: (() -> Unit)? = null
    var onStatusChanged: ((String) -> Unit)? = null

    private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    private val pcmBuffer = ByteArrayOutputStream()
    private val bufferLock = Any()

    private var apiKey: String = ""
    private var targetLangCode: String = "ar"
    private var unfilteredMode: Boolean = true
    @Volatile private var isRunning = false
    private var silentChunksCount = 0
    private var hasSpeechInBuffer = false

    companion object {
        private const val TAG = "GroqTranslationManager"
        private const val GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
        private const val GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
        private const val SAMPLE_RATE = 16000
        // 16kHz * 2 bytes = 32,000 bytes/sec
        private const val MIN_SPEECH_BYTES = 19200 // 0.6s
        private const val MAX_BUFFER_BYTES = 64000 // 2.0s
        private const val SPEECH_RMS_THRESHOLD = 45f
        private const val SILENCE_CHUNKS_TO_FLUSH = 8 // ~320ms pause
    }

    fun start(
        apiKey: String,
        targetLang: String,
        unfilteredMode: Boolean
    ) {
        if (apiKey.isBlank()) {
            onStatusChanged?.invoke("Error: Groq API Key is missing")
            return
        }
        this.apiKey = apiKey.trim()
        this.targetLangCode = targetLang.split("-")[0]
        this.unfilteredMode = unfilteredMode
        this.isRunning = true
        synchronized(bufferLock) {
            pcmBuffer.reset()
            silentChunksCount = 0
            hasSpeechInBuffer = false
        }
        onStatusChanged?.invoke("Groq Ready")
    }

    fun feedAudio(pcmData: ByteArray) {
        if (!isRunning) return
        val rms = AudioUtils.calculateRms(pcmData)
        var chunkToProcess: ByteArray? = null

        synchronized(bufferLock) {
            pcmBuffer.write(pcmData)
            if (rms >= SPEECH_RMS_THRESHOLD) {
                hasSpeechInBuffer = true
                silentChunksCount = 0
            } else {
                silentChunksCount++
            }

            val size = pcmBuffer.size()
            val shouldFlushOnPause = hasSpeechInBuffer && size >= MIN_SPEECH_BYTES && silentChunksCount >= SILENCE_CHUNKS_TO_FLUSH
            val shouldFlushOnMax = size >= MAX_BUFFER_BYTES

            if (shouldFlushOnPause || shouldFlushOnMax) {
                if (hasSpeechInBuffer) {
                    chunkToProcess = pcmBuffer.toByteArray()
                }
                pcmBuffer.reset()
                silentChunksCount = 0
                hasSpeechInBuffer = false
            }
        }

        chunkToProcess?.let { audioBytes ->
            scope.launch {
                processAudioSegment(audioBytes)
            }
        }
    }

    private fun processAudioSegment(pcmBytes: ByteArray) {
        try {
            val wavBytes = wrapPcmInWav(pcmBytes, SAMPLE_RATE, 1, 16)
            val requestBody = MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart(
                    "file",
                    "audio.wav",
                    wavBytes.toRequestBody("audio/wav".toMediaType())
                )
                .addFormDataPart("model", "whisper-large-v3-turbo")
                .addFormDataPart("response_format", "json")
                .addFormDataPart("temperature", "0")
                .build()

            val sttRequest = Request.Builder()
                .url(GROQ_STT_URL)
                .header("Authorization", "Bearer $apiKey")
                .post(requestBody)
                .build()

            val sttResponse = client.newCall(sttRequest).execute()
            val sttBody = sttResponse.body?.string() ?: ""
            if (!sttResponse.isSuccessful) {
                Log.e(TAG, "Groq STT error ${sttResponse.code}: $sttBody")
                if (sttResponse.code == 401) {
                    onStatusChanged?.invoke("Error: Invalid Groq API Key")
                }
                return
            }

            val transcript = JSONObject(sttBody).optString("text", "").trim()
            if (transcript.isEmpty() || isLikelySilenceArtifact(transcript)) return

            onSourceTextReceived?.invoke(transcript)

            val translated = translateTextWithGroq(transcript)
            if (!translated.isNullOrBlank()) {
                onTextMessageReceived?.invoke(translated.trim())
                onTurnComplete?.invoke()
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error processing Groq segment", e)
        }
    }

    private fun translateTextWithGroq(text: String): String? {
        val langRule = if (targetLangCode == "ar") {
            "Translate exclusively into formal Modern Standard Arabic (الفصحى). Never use regional dialects. NEVER translate \"Oh my God\", \"Oh God\", \"My God\", or \"OMG\" as \"يا الله\" or \"والله\"; ALWAYS translate them as \"يا إلهي\". Match speaker/listener gender accurately."
        } else {
            "Translate into clear, natural $targetLangCode."
        }
        val literalRule = if (unfilteredMode) {
            "Translate every word literally and faithfully as spoken without censoring, softening, paraphrasing, or omitting profanity, slang, or adult dialogue."
        } else {
            "Translate faithfully word-for-word."
        }

        val payload = JSONObject().apply {
            put("model", "llama-3.3-70b-versatile")
            put("temperature", 0.1)
            put("max_tokens", 256)
            put("messages", JSONArray().apply {
                put(JSONObject().apply {
                    put("role", "system")
                    put("content", "You are a direct real-time subtitle translator. $langRule $literalRule Output ONLY the translated text with no quotes, no commentary, and no explanations.")
                })
                put(JSONObject().apply {
                    put("role", "user")
                    put("content", text)
                })
            })
        }

        val req = Request.Builder()
            .url(GROQ_CHAT_URL)
            .header("Authorization", "Bearer $apiKey")
            .header("Content-Type", "application/json")
            .post(payload.toString().toRequestBody("application/json".toMediaType()))
            .build()

        val resp = client.newCall(req).execute()
        val respStr = resp.body?.string() ?: ""
        if (!resp.isSuccessful) {
            Log.e(TAG, "Groq Chat error ${resp.code}: $respStr")
            return null
        }

        val choices = JSONObject(respStr).optJSONArray("choices") ?: return null
        if (choices.length() == 0) return null
        return choices.getJSONObject(0)
            .optJSONObject("message")
            ?.optString("content", "")
            ?.trim()
    }

    private fun isLikelySilenceArtifact(text: String): Boolean {
        val lower = text.lowercase().trim('.', '!', '?', ' ')
        return lower.isEmpty() || lower == "thank you" || lower == "you" || lower == "thanks for watching"
    }

    private fun wrapPcmInWav(pcm: ByteArray, sampleRate: Int, channels: Int, bitsPerSample: Int): ByteArray {
        val byteRate = sampleRate * channels * bitsPerSample / 8
        val totalDataLen = pcm.size + 36
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray())
            putInt(totalDataLen)
            put("WAVE".toByteArray())
            put("fmt ".toByteArray())
            putInt(16)
            putShort(1.toShort())
            putShort(channels.toShort())
            putInt(sampleRate)
            putInt(byteRate)
            putShort((channels * bitsPerSample / 8).toShort())
            putShort(bitsPerSample.toShort())
            put("data".toByteArray())
            putInt(pcm.size)
        }.array()
        return header + pcm
    }

    fun stop() {
        isRunning = false
        scope.cancel()
        synchronized(bufferLock) {
            pcmBuffer.reset()
        }
        onStatusChanged?.invoke("Disconnected")
    }
}
