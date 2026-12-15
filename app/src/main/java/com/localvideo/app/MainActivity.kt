package com.localvideo.app

import android.app.Activity
import android.graphics.Bitmap
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : Activity() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var playJob: Job? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val status = TextView(this).apply {
            text = "Готово к генерации (8 кадров, 128x128)"
            gravity = Gravity.CENTER
            setPadding(24, 48, 24, 24)
        }
        val preview = ImageView(this).apply {
            layoutParams = LinearLayout.LayoutParams(768, 768).apply {
                gravity = Gravity.CENTER_HORIZONTAL
            }
            scaleType = ImageView.ScaleType.FIT_CENTER
        }
        val button = Button(this).apply {
            text = "Сгенерировать"
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            addView(status)
            addView(preview)
            addView(button)
        }
        setContentView(root)

        button.setOnClickListener {
            button.isEnabled = false
            playJob?.cancel()
            status.text = "Идёт инференс на CPU..."

            scope.launch {
                val frames = withContext(Dispatchers.Default) {
                    LocalVideoGenerator(applicationContext).use { gen ->
                        val raw = gen.generate(steps = 10, seed = System.currentTimeMillis())
                        tensorToBitmaps(raw, gen.frames, gen.height, gen.width)
                    }
                }
                status.text = "Готово (цикл 8 FPS, необученные веса)"
                button.isEnabled = true
                playJob = scope.launch {
                    var idx = 0
                    while (isActive) {
                        preview.setImageBitmap(frames[idx % frames.size])
                        idx++
                        delay(125L)
                    }
                }
            }
        }
    }

    private fun tensorToBitmaps(
        data: FloatArray,
        frames: Int,
        height: Int,
        width: Int
    ): List<Bitmap> {
        val plane = frames * height * width
        val frameSize = height * width
        return List(frames) { t ->
            val pixels = IntArray(frameSize)
            val baseT = t * frameSize
            for (i in 0 until frameSize) {
                val r = (data[baseT + i].coerceIn(0f, 1f) * 255f).toInt()
                val g = (data[plane + baseT + i].coerceIn(0f, 1f) * 255f).toInt()
                val b = (data[2 * plane + baseT + i].coerceIn(0f, 1f) * 255f).toInt()
                pixels[i] = Color.rgb(r, g, b)
            }
            Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        scope.cancel()
    }
}
