package com.detectorra.app

import android.content.Context
import android.graphics.Bitmap
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.max
import kotlin.math.min

/** Una detección: clase 1..5 (0 = fondo), score y caja normalizada (ymin, xmin, ymax, xmax). */
data class Deteccion(val clase: Int, val score: Float, val ymin: Float, val xmin: Float, val ymax: Float, val xmax: Float)

/** Parámetros leídos de config_inferencia.json (contrato del modelo). */
data class ConfigInferencia(
    val archivoModelo: String, val sha256: String, val archivoEtiquetas: String, val lado: Int,
    val umbralScore: Float, val umbralMin: Float, val umbralMax: Float, val umbralNms: Float, val maxDetecciones: Int,
) {
    companion object {
        fun leer(ctx: Context): ConfigInferencia {
            val j = JSONObject(ctx.assets.open("config_inferencia.json").bufferedReader().readText())
            val m = j.getJSONObject("modelo"); val p = j.getJSONObject("posprocesado")
            val forma = j.getJSONObject("entrada").getJSONArray("forma")
            return ConfigInferencia(
                m.getString("archivo"), m.getString("sha256"), m.getString("etiquetas"), forma.getInt(1),
                p.getDouble("umbral_score_defecto").toFloat(), p.getDouble("umbral_score_minimo").toFloat(),
                p.getDouble("umbral_score_maximo").toFloat(), p.getDouble("umbral_nms_iou").toFloat(),
                p.getInt("max_detecciones"),
            )
        }
    }
}

/**
 * Inferencia local con LiteRT (org.tensorflow.lite.Interpreter). No es seguro entre hilos: usar desde un solo hilo.
 * Entrada [1,lado,lado,3] float32 RGB en [0,1]; salidas identificadas por shape (scores [1,A,6], boxes [1,A,4]).
 */
class Detector(ctx: Context, val cfg: ConfigInferencia = ConfigInferencia.leer(ctx), hilos: Int = 4) : AutoCloseable {
    val etiquetas: List<String> = ctx.assets.open(cfg.archivoEtiquetas).bufferedReader().readLines()
        .map { it.trim() }.filter { it.isNotEmpty() }
    val sha256Modelo: String
    private val interprete: Interpreter
    private val idxCajas: Int
    private val idxScores: Int
    private val nAnchors: Int
    private val entrada = ByteBuffer.allocateDirect(cfg.lado * cfg.lado * 3 * 4).order(ByteOrder.nativeOrder())
    private val valores = FloatArray(cfg.lado * cfg.lado * 3)

    init {
        val bytes = ctx.assets.open(cfg.archivoModelo).use { it.readBytes() }
        sha256Modelo = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        val buf = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply { put(bytes); rewind() }
        interprete = Interpreter(buf, Interpreter.Options().setNumThreads(hilos))
        val formas = (0 until interprete.outputTensorCount).map { interprete.getOutputTensor(it).shape() }
        idxCajas = formas.indexOfFirst { it.last() == 4 }
        idxScores = formas.indexOfFirst { it.last() == etiquetas.size }
        check(idxCajas >= 0 && idxScores >= 0) { "Salidas inesperadas: ${formas.map { it.toList() }}" }
        nAnchors = formas[idxCajas][1]
    }

    private val salCajas by lazy { Array(1) { Array(nAnchors) { FloatArray(4) } } }
    private val salScores by lazy { Array(1) { Array(nAnchors) { FloatArray(etiquetas.size) } } }

    /** Bitmap ya orientado (cualquier tamaño) -> tensor de entrada (redimensión idéntica a tf.image.resize). */
    fun preprocesar(bmp: Bitmap) = cargarEntrada(redimensionarComoTF(bmp, cfg.lado, valores))

    /** Arreglo ARGB ya orientado [w*h] -> tensor de entrada (misma redimensión que tf.image.resize). */
    fun preprocesar(pix: IntArray, w: Int, h: Int) = cargarEntrada(redimensionarComoTF(pix, w, h, cfg.lado, valores))

    /** Carga directamente un tensor [lado*lado*3] RGB en [0,1] (p. ej. el tensor exacto de Python). */
    fun cargarEntrada(v: FloatArray) {
        require(v.size == cfg.lado * cfg.lado * 3)
        entrada.rewind(); entrada.asFloatBuffer().put(v); entrada.rewind()
    }

    /** Copia del tensor de entrada actual (para diagnóstico). */
    fun entradaActual(): FloatArray = FloatArray(cfg.lado * cfg.lado * 3).also {
        entrada.rewind(); entrada.asFloatBuffer().get(it); entrada.rewind()
    }

    /** Ejecuta el modelo sobre el tensor preparado por [preprocesar]. */
    fun inferir() {
        val salidas = hashMapOf<Int, Any>(idxCajas to salCajas, idxScores to salScores)
        interprete.runForMultipleInputsOutputs(arrayOf<Any>(entrada), salidas)
    }

    /** Score >= umbral y NMS por clase (IoU > umbralNms se suprime), ordenado por score, máximo maxDetecciones. */
    fun posprocesar(umbral: Float = cfg.umbralScore): List<Deteccion> {
        val cajas = salCajas[0]; val scores = salScores[0]
        val res = ArrayList<Deteccion>()
        for (c in 1 until etiquetas.size) {
            val cand = (0 until nAnchors).filter { scores[it][c] >= umbral }.sortedByDescending { scores[it][c] }
            val elegidos = ArrayList<Int>()
            for (i in cand) {
                if (elegidos.size >= cfg.maxDetecciones) break
                if (elegidos.none { iou(cajas[it], cajas[i]) > cfg.umbralNms }) elegidos.add(i)
            }
            elegidos.mapTo(res) { val b = cajas[it]; Deteccion(c, scores[it][c], b[0], b[1], b[2], b[3]) }
        }
        return res.sortedByDescending { it.score }.take(cfg.maxDetecciones)
    }

    fun detectar(bmp: Bitmap, umbral: Float = cfg.umbralScore): List<Deteccion> {
        preprocesar(bmp); inferir(); return posprocesar(umbral)
    }

    override fun close() = interprete.close()

    companion object {
        fun iou(a: FloatArray, b: FloatArray): Float {
            val iy = max(0f, min(a[2], b[2]) - max(a[0], b[0])); val ix = max(0f, min(a[3], b[3]) - max(a[1], b[1]))
            val inter = iy * ix
            val ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            return if (ua <= 0f) 0f else inter / ua
        }
        fun iou(a: Deteccion, b: Deteccion) =
            iou(floatArrayOf(a.ymin, a.xmin, a.ymax, a.xmax), floatArrayOf(b.ymin, b.xmin, b.ymax, b.xmax))
    }
}
