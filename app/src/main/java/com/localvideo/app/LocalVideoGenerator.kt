package com.localvideo.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sqrt
import kotlin.random.Random

class LocalVideoGenerator(context: Context, assetName: String = "tiny_video_unet.onnx") : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    val frames = 8
    val height = 128
    val width = 128
    private val totalSize = 3 * frames * height * width

    init {
        val modelBytes = context.assets.open(assetName).use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelBytes, opts)
    }

    fun generate(steps: Int = 20, seed: Long = 42L): FloatArray {
        val rng = Random(seed)
        val x = FloatArray(totalSize) { nextGaussian(rng) }
        val alphasCumprod = buildCosineAlphasCumprod(steps)

        for (step in steps - 1 downTo 0) {
            val xTensor = OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(x),
                longArrayOf(1, 3, frames.toLong(), height.toLong(), width.toLong())
            )
            val tTensor = OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(longArrayOf(step.toLong())),
                longArrayOf(1)
            )

            val eps = try {
                session.run(mapOf("noisy_video" to xTensor, "timestep" to tTensor)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val nested = result[0].value as Array<Array<Array<Array<FloatArray>>>>
                    flatten(nested)
                }
            } finally {
                xTensor.close()
                tTensor.close()
            }

            val aBar = alphasCumprod[step]
            val aBarPrev = if (step > 0) alphasCumprod[step - 1] else 1.0f
            val alpha = aBar / aBarPrev
            val beta = (1.0f - alpha).coerceIn(1e-5f, 0.999f)
            val invSqrtAlpha = 1.0f / sqrt(alpha)
            val noiseScale = beta / sqrt(1.0f - aBar)
            val sigma = if (step > 0) sqrt(beta * (1.0f - aBarPrev) / (1.0f - aBar)) else 0.0f

            for (i in 0 until totalSize) {
                val z = if (step > 0) nextGaussian(rng) else 0.0f
                x[i] = invSqrtAlpha * (x[i] - noiseScale * eps[i]) + sigma * z
            }
        }

        for (i in 0 until totalSize) {
            x[i] = ((x[i].coerceIn(-1.0f, 1.0f) + 1.0f) * 0.5f)
        }
        return x
    }

    private fun flatten(src: Array<Array<Array<Array<FloatArray>>>>): FloatArray {
        val out = FloatArray(totalSize)
        var idx = 0
        for (c in 0 until 3) {
            for (t in 0 until frames) {
                for (y in 0 until height) {
                    val row = src[0][c][t][y]
                    System.arraycopy(row, 0, out, idx, width)
                    idx += width
                }
            }
        }
        return out
    }

    private fun buildCosineAlphasCumprod(steps: Int): FloatArray {
        val s = 0.008
        fun f(t: Double): Double {
            val v = cos(((t + s) / (1.0 + s)) * (PI / 2.0))
            return v * v
        }
        val f0 = f(0.0)
        return FloatArray(steps) { i ->
            val ratio = (i + 1).toDouble() / steps.toDouble()
            (f(ratio) / f0).toFloat().coerceIn(1e-5f, 0.9999f)
        }
    }

    private fun nextGaussian(rng: Random): Float {
        val u1 = rng.nextDouble().coerceAtLeast(1e-7)
        val u2 = rng.nextDouble()
        return (sqrt(-2.0 * kotlin.math.ln(u1)) * cos(2.0 * PI * u2)).toFloat()
    }

    override fun close() {
        session.close()
    }
}
