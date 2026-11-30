package com.detectorra.app

import android.content.Context
import android.media.Image
import android.os.SystemClock
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

/** Copia de un fotograma YUV_420_888 de ARCore (la Image se cierra enseguida; el resto se hace en otro hilo). */
class CuadroYuv(
    val w: Int, val h: Int, val y: ByteArray, val filaY: Int, val pixY: Int,
    val u: ByteArray, val v: ByteArray, val filaUV: Int, val pixUV: Int, val tCaptura: Long,
) {
    companion object {
        fun copiar(img: Image): CuadroYuv {
            val p = img.planes
            fun bytes(i: Int) = p[i].buffer.duplicate().let { b -> ByteArray(b.remaining()).also { b.get(it) } }
            return CuadroYuv(img.width, img.height, bytes(0), p[0].rowStride, p[0].pixelStride,
                bytes(1), bytes(2), p[1].rowStride, p[1].pixelStride, SystemClock.elapsedRealtimeNanos())
        }
    }

    /** RGB empaquetado del píxel (x, y) de la imagen SIN girar (YUV BT.601 de rango completo). */
    private fun rgb(x: Int, y: Int): Int {
        val yv = (this.y[y * filaY + x * pixY].toInt() and 0xFF).toFloat()
        val iuv = (y shr 1) * filaUV + (x shr 1) * pixUV
        val uv = (u[iuv].toInt() and 0xFF) - 128f; val vv = (v[iuv].toInt() and 0xFF) - 128f
        val r = (yv + 1.402f * vv).toInt().coerceIn(0, 255)
        val g = (yv - 0.344136f * uv - 0.714136f * vv).toInt().coerceIn(0, 255)
        val b = (yv + 1.772f * uv).toInt().coerceIn(0, 255)
        return (r shl 16) or (g shl 8) or b
    }

    /**
     * Tensor del modelo directamente desde YUV: mismo resultado que girar la imagen (aArgbGirado) y redimensionarla
     * como tf.image.resize (bilineal, half-pixel centers, sin antialias; mismos 4 vecinos y pesos; verificado contra
     * Python con diferencia 0 en las 4 rotaciones, etapa 3), pero solo convierte los píxeles muestreados
     * (≈ 4·lado² en vez de w·h). Devuelve el tamaño de la imagen girada.
     */
    fun aTensor(rot: Int, lado: Int, destino: FloatArray): Pair<Int, Int> {
        val ow = if (rot == 90 || rot == 270) h else w; val oh = if (rot == 90 || rot == 270) w else h
        val escX = ow.toFloat() / lado; val escY = oh.toFloat() / lado
        val x0 = IntArray(lado); val x1 = IntArray(lado); val lx = FloatArray(lado)
        for (j in 0 until lado) {
            val enX = (j + 0.5f) * escX - 0.5f; val f = kotlin.math.floor(enX)
            x0[j] = maxOf(f.toInt(), 0); x1[j] = minOf(kotlin.math.ceil(enX).toInt(), ow - 1); lx[j] = enX - f
        }
        // Píxel (xu, yu) de la imagen girada -> (x, y) de la imagen sin girar (inversa de aArgbGirado).
        fun px(xu: Int, yu: Int): Int = when (rot) {
            90 -> rgb(yu, h - 1 - xu)
            180 -> rgb(w - 1 - xu, h - 1 - yu)
            270 -> rgb(w - 1 - yu, xu)
            else -> rgb(xu, yu)
        }
        var k = 0
        for (i in 0 until lado) {
            val enY = (i + 0.5f) * escY - 0.5f; val f = kotlin.math.floor(enY)
            val y0 = maxOf(f.toInt(), 0); val y1 = minOf(kotlin.math.ceil(enY).toInt(), oh - 1); val ly = enY - f
            for (j in 0 until lado) {
                val tl = px(x0[j], y0); val tr = px(x1[j], y0); val bl = px(x0[j], y1); val br = px(x1[j], y1)
                var desp = 16
                while (desp >= 0) {
                    val a = ((tl shr desp) and 0xFF).toFloat(); val b = ((tr shr desp) and 0xFF).toFloat()
                    val c = ((bl shr desp) and 0xFF).toFloat(); val d = ((br shr desp) and 0xFF).toFloat()
                    val arriba = a + (b - a) * lx[j]; val abajo = c + (d - c) * lx[j]
                    destino[k++] = (arriba + (abajo - arriba) * ly) / 255f
                    desp -= 8
                }
            }
        }
        return ow to oh
    }

    /**
     * YUV (rango completo BT.601, el de las cámaras Android) -> ARGB girado `rot` grados en sentido horario para
     * quedar como lo ve el usuario. Devuelve (píxeles, ancho, alto) de la imagen girada.
     */
    fun aArgbGirado(rot: Int): Triple<IntArray, Int, Int> {
        val (ow, oh) = if (rot == 90 || rot == 270) h to w else w to h
        val out = IntArray(w * h)
        for (yy in 0 until h) {
            val fy = yy * filaY; val fuv = (yy shr 1) * filaUV
            for (xx in 0 until w) {
                val yv = (y[fy + xx * pixY].toInt() and 0xFF).toFloat()
                val iuv = fuv + (xx shr 1) * pixUV
                val uv = (u[iuv].toInt() and 0xFF) - 128f; val vv = (v[iuv].toInt() and 0xFF) - 128f
                val r = (yv + 1.402f * vv).toInt().coerceIn(0, 255)
                val g = (yv - 0.344136f * uv - 0.714136f * vv).toInt().coerceIn(0, 255)
                val b = (yv + 1.772f * uv).toInt().coerceIn(0, 255)
                val idx = when (rot) {
                    90 -> xx * h + (h - 1 - yy)                    // (x', y') = (h-1-y, x); ancho girado = h
                    180 -> (h - 1 - yy) * w + (w - 1 - xx)
                    270 -> (w - 1 - xx) * h + yy                   // (x', y') = (y, w-1-x); ancho girado = h
                    else -> yy * w + xx
                }
                out[idx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return Triple(out, ow, oh)
    }
}

/**
 * Resultado de una inferencia en vivo; las cajas están normalizadas en el marco GIRADO (como lo ve el usuario).
 * Conserva el fotograma de origen para poder guardarlo como evidencia (etapa 5).
 */
class ResultadoVivo(
    val dets: List<Deteccion>, val rot: Int, val anchoImg: Int, val altoImg: Int,
    val msConversion: Double, val msInferencia: Double, val msTotal: Double, val tFin: Long,
    val cuadro: CuadroYuv,
)

/** Número de inferencias que se usan para las estadísticas de latencia (≈ 12–15 s a 7–8 FPS). */
const val MAX_HISTORIAL = 100

/** Estadísticas de latencia: (media, mediana, p95) en ms de conversión, inferencia y total; FPS medios de detección. */
data class ResumenLatencias(
    val n: Int, val conversion: Triple<Double, Double, Double>, val inferencia: Triple<Double, Double, Double>,
    val total: Triple<Double, Double, Double>, val fps: Double,
)

/** Caja ya transformada a píxeles de la vista. */
data class CajaVista(val det: Deteccion, val izq: Float, val arriba: Float, val der: Float, val abajo: Float)

/**
 * Inferencia en un hilo propio. Si está ocupado, el fotograma se descarta (nunca se acumula latencia).
 * El detector se usa solo desde ese hilo.
 */
class AnalizadorEnVivo(ctx: Context) : AutoCloseable {
    private val hilo = Executors.newSingleThreadExecutor { Thread(it, "inferencia").apply { priority = Thread.NORM_PRIORITY } }
    private val ocupado = AtomicBoolean(false)
    val ultimo = AtomicReference<ResultadoVivo?>(null)
    private val detector: Detector = Detector(ctx.applicationContext)
    val cfg get() = detector.cfg
    val sha256Modelo get() = detector.sha256Modelo
    private val tensor = FloatArray(detector.cfg.lado * detector.cfg.lado * 3)

    fun libre(): Boolean = !ocupado.get()

    // ---- Etapa 6 (3.10 B.6): estadísticas de latencia de las últimas inferencias.
    private val historial = ArrayDeque<DoubleArray>()          // [conversión, inferencia, total] en ms
    private val tiempos = ArrayDeque<Long>()                   // tFin de cada inferencia (para los FPS)

    private fun registrar(conv: Double, inf: Double, total: Double, tFin: Long) = synchronized(historial) {
        historial.addLast(doubleArrayOf(conv, inf, total)); tiempos.addLast(tFin)
        while (historial.size > MAX_HISTORIAL) { historial.removeFirst(); tiempos.removeFirst() }
    }

    /** Media, mediana y percentil 95 de las últimas [MAX_HISTORIAL] inferencias; null si aún no hay ninguna. */
    fun resumenLatencias(): ResumenLatencias? = synchronized(historial) {
        if (historial.isEmpty()) return null
        fun stats(i: Int): Triple<Double, Double, Double> {
            val v = historial.map { it[i] }.sorted()
            return Triple(v.average(), v[v.size / 2], v[((v.size - 1) * 0.95).toInt()])
        }
        val fps = if (tiempos.size >= 2) (tiempos.size - 1) * 1e9 / (tiempos.last() - tiempos.first()) else 0.0
        ResumenLatencias(historial.size, stats(0), stats(1), stats(2), fps)
    }

    fun enviar(cuadro: CuadroYuv, rot: Int): Boolean {
        if (!ocupado.compareAndSet(false, true)) return false
        hilo.execute {
            try {
                val t0 = SystemClock.elapsedRealtimeNanos()
                val (w, h) = cuadro.aTensor(rot, detector.cfg.lado, tensor)
                detector.cargarEntrada(tensor)
                val t1 = SystemClock.elapsedRealtimeNanos()
                detector.inferir()
                val t2 = SystemClock.elapsedRealtimeNanos()
                // Se posprocesa al umbral mínimo; la interfaz filtra con el umbral elegido (equivalente: el NMS
                // por clase solo suprime con cajas de score mayor).
                val dets = detector.posprocesar(detector.cfg.umbralMin)
                val t3 = SystemClock.elapsedRealtimeNanos()
                ultimo.set(ResultadoVivo(dets, rot, w, h, (t1 - t0) / 1e6, (t2 - t1) / 1e6,
                    (t3 - cuadro.tCaptura) / 1e6, t3, cuadro))
                registrar((t1 - t0) / 1e6, (t2 - t1) / 1e6, (t3 - cuadro.tCaptura) / 1e6, t3)
            } finally {
                ocupado.set(false)
            }
        }
        return true
    }

    override fun close() {
        hilo.execute { detector.close() }
        hilo.shutdown()
    }
}

/**
 * Rotación (0/90/180/270, horario) que lleva la imagen de CPU a como la ve el usuario, deducida de la propia
 * transformación de ARCore (imagen normalizada -> vista). No depende de la orientación del sensor ni de la pantalla.
 */
fun rotacionImagen(frame: Frame): Int {
    val ent = floatArrayOf(0f, 0f, 1f, 0f)
    val sal = FloatArray(4)
    frame.transformCoordinates2d(Coordinates2d.IMAGE_NORMALIZED, ent, Coordinates2d.VIEW, sal)
    val dx = sal[2] - sal[0]; val dy = sal[3] - sal[1]          // hacia dónde apunta el eje x de la imagen
    return if (abs(dx) >= abs(dy)) { if (dx > 0) 0 else 180 } else { if (dy > 0) 90 else 270 }
}

/** Caja normalizada en el marco girado -> coordenadas normalizadas de la imagen sin girar. */
private fun aImagenSinGirar(xu: Float, yu: Float, rot: Int): Pair<Float, Float> = when (rot) {
    90 -> yu to 1f - xu
    180 -> 1f - xu to 1f - yu
    270 -> 1f - yu to xu
    else -> xu to yu
}

/** Transforma las detecciones a píxeles de la vista con el fotograma actual (incluye el recorte de pantalla). */
fun aVista(frame: Frame, res: ResultadoVivo, umbral: Float): List<CajaVista> {
    val dets = res.dets.filter { it.score >= umbral }
    if (dets.isEmpty()) return emptyList()
    val ent = FloatArray(dets.size * 8)
    dets.forEachIndexed { i, d ->
        val esquinas = listOf(d.xmin to d.ymin, d.xmax to d.ymin, d.xmax to d.ymax, d.xmin to d.ymax)
        esquinas.forEachIndexed { k, (x, y) ->
            val (xi, yi) = aImagenSinGirar(x, y, res.rot); ent[i * 8 + k * 2] = xi; ent[i * 8 + k * 2 + 1] = yi
        }
    }
    val sal = FloatArray(ent.size)
    frame.transformCoordinates2d(Coordinates2d.IMAGE_NORMALIZED, ent, Coordinates2d.VIEW, sal)
    return dets.mapIndexed { i, d ->
        val xs = (0 until 4).map { sal[i * 8 + it * 2] }; val ys = (0 until 4).map { sal[i * 8 + it * 2 + 1] }
        CajaVista(d, xs.min(), ys.min(), xs.max(), ys.max())
    }
}
