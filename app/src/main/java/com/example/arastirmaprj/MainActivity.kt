package com.example.arastirmaprj

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.view.animation.AnimationUtils
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.example.arastirmaprj.ml.DeepfakeModel
import org.tensorflow.lite.DataType
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp

class MainActivity : AppCompatActivity() {

    private lateinit var mainImageView: ImageView
    private lateinit var scanLine: View
    private lateinit var scanningStatusText: TextView
    private lateinit var resultText: TextView
    private lateinit var subtitleInstruction: TextView
    private var selectedBitmap: Bitmap? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        mainImageView = findViewById(R.id.main_image_view)
        scanLine = findViewById(R.id.scan_line)
        scanningStatusText = findViewById(R.id.scanning_status_text)
        resultText = findViewById(R.id.result_text)
        subtitleInstruction = findViewById(R.id.subtitle_instruction)

        findViewById<Button>(R.id.select_image_btn).setOnClickListener {
            val intent = Intent(Intent.ACTION_PICK)
            intent.type = "image/*"
            startActivityForResult(intent, 100)
        }

        findViewById<Button>(R.id.run_system_btn).setOnClickListener {
            selectedBitmap?.let {
                startAnalysis()
            } ?: run {
                resultText.text = "LÜTFEN GÖRSEL SEÇİN"
                resultText.setTextColor(Color.RED)
            }
        }
    }

    private fun startAnalysis() {
        scanLine.visibility = View.VISIBLE
        scanningStatusText.visibility = View.VISIBLE
        resultText.text = "ANALİZ EDİLİYOR..."
        resultText.setTextColor(Color.parseColor("#22d3ee"))

        val animation = AnimationUtils.loadAnimation(this, R.anim.scan_anim)
        scanLine.startAnimation(animation)

        scanLine.postDelayed({
            selectedBitmap?.let { runModelInference(it) }
        }, 3000)
    }

    private fun runModelInference(bitmap: Bitmap) {
        try {
            val model = DeepfakeModel.newInstance(this)
            val inputBitmap = Bitmap.createScaledBitmap(bitmap, 299, 299, true)
                .copy(Bitmap.Config.ARGB_8888, true)

            val imageProcessor = ImageProcessor.Builder()
                .add(NormalizeOp(127.5f, 127.5f))
                .build()

            var tensorImage = TensorImage(DataType.FLOAT32)
            tensorImage.load(inputBitmap)
            tensorImage = imageProcessor.process(tensorImage)

            val outputs = model.process(tensorImage.tensorBuffer)
            val confidence = outputs.outputFeature0AsTensorBuffer.floatArray[0]

            runOnUiThread { updateUIWithResult(confidence) }
            model.close()
        } catch (e: Exception) {
            runOnUiThread {
                resultText.text = "SİSTEM MEŞGUL / HATA"
                resultText.setTextColor(Color.YELLOW)
                stopAnimations()
            }
        }
    }

    private fun updateUIWithResult(confidence: Float) {
        stopAnimations()
        if (confidence < 0.994) {
            resultText.text = "SONUÇ: GERÇEK GÖRSEL"
            resultText.setTextColor(Color.GREEN)
        } else {
            resultText.text = "SONUÇ: SAHTE / DEEPFAKE"
            resultText.setTextColor(Color.RED)
        }
    }

    private fun stopAnimations() {
        scanningStatusText.visibility = View.GONE
        scanLine.clearAnimation()
        scanLine.visibility = View.INVISIBLE
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == 100 && resultCode == Activity.RESULT_OK && data != null) {
            val imageUri: Uri? = data.data
            imageUri?.let { uri ->
                try {
                    val options = BitmapFactory.Options().apply {
                        inJustDecodeBounds = false
                        inSampleSize = 2
                    }
                    val inputStream = contentResolver.openInputStream(uri)
                    selectedBitmap = BitmapFactory.decodeStream(inputStream, null, options)

                    // KRİTİK NOKTA: Analiz görseli gelince oranı koru, boşluk kalabilir.
                    mainImageView.scaleType = ImageView.ScaleType.FIT_CENTER
                    mainImageView.setImageBitmap(selectedBitmap)

                    subtitleInstruction.visibility = View.GONE
                    resultText.text = "GÖRSEL ANALİZE HAZIR"
                    resultText.setTextColor(Color.WHITE)
                } catch (e: Exception) {
                    resultText.text = "GÖRSEL YÜKLENEMEDİ"
                }
            }
        }
    }
}