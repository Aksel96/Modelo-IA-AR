package com.detectorra.app

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.RectF
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

/** Colores por clase del modelo (1 = bolígrafo, 2 = laptop, 3 = libro, 4 = moneda, 5 = mouse), en ARGB. */
private val COLORES_CLASE = intArrayOf(
    0xFFE53935.toInt(), 0xFF1E88E5.toInt(), 0xFF43A047.toInt(), 0xFFFDD835.toInt(), 0xFF8E24AA.toInt(),
)

fun colorClase(clase: Int): Int = COLORES_CLASE[(clase - 1).coerceIn(0, COLORES_CLASE.size - 1)]

/** Estado de la sesión que se anota en la evidencia (además de las detecciones). */
data class ContextoEvidencia(
    val umbral: Float, val sha256Modelo: String, val panel: String?, val estadoAncla: String,
    val msColocacion: Long?, val fps: Double, val latencias: ResumenLatencias?,
)

/**
 * Evidencia para el reporte (3.10): el fotograma de cámara que analizó el modelo, ya orientado, con las cajas
 * (sólidas las que superan el umbral; discontinuas y grises las que quedan por debajo, desde el umbral mínimo de la
 * app) y una franja inferior con fecha, modelo, umbral, latencias, detecciones y estado del panel.
 * Se guarda como PNG en Imágenes/DetectorRA (Android 10+) o en la carpeta de la app (versiones anteriores).
 * Devuelve el nombre del archivo guardado.
 */
fun guardarEvidencia(ctx: Context, res: ResultadoVivo, c: ContextoEvidencia, nombres: Map<Int, String>): String {
    val (pix, w, h) = res.cuadro.aArgbGirado(res.rot)
    val foto = Bitmap.createBitmap(pix, w, h, Bitmap.Config.ARGB_8888)

    val fecha = Date()
    val sobre = res.dets.filter { it.score >= c.umbral }
    val bajo = res.dets.filter { it.score < c.umbral }
    fun lista(ds: List<Deteccion>) = if (ds.isEmpty()) "ninguna" else
        ds.joinToString(" · ") { "${nombres[it.clase] ?: "?"} ${(it.score * 100).roundToInt()}%" }
    val lineas = buildList {
        add("Detector RA · " + SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(fecha) +
                " · modelo ${c.sha256Modelo.take(8)} · umbral ${(c.umbral * 100).roundToInt()}%")
        add("Imagen ${res.anchoImg}×${res.altoImg} · conversión %.0f ms · inferencia %.0f ms · total %.0f ms · %.1f FPS"
            .format(res.msConversion, res.msInferencia, res.msTotal, c.fps))
        c.latencias?.let { l ->
            fun f(t: Triple<Double, Double, Double>) = "%.0f / %.0f / %.0f".format(t.first, t.second, t.third)
            add("Últimas ${l.n} inferencias (media / mediana / p95, ms): inferencia ${f(l.inferencia)} · " +
                    "conversión ${f(l.conversion)} · total ${f(l.total)} · %.1f FPS".format(l.fps))
        }
        add("Detecciones ≥ umbral (${sobre.size}): ${lista(sobre)}")
        add("Bajo el umbral (${bajo.size}): ${lista(bajo)}")
        add("Panel: ${c.panel ?: "ninguno"} · ancla ${c.estadoAncla}" +
                (c.msColocacion?.let { " · selección → panel $it ms" } ?: ""))
    }

    val tam = w / 34f
    val pTexto = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { textSize = tam; color = 0xFFFFFFFF.toInt() }
    val margen = (tam * 0.8f).toInt()
    val texto = lineas.joinToString("\n")
    val capa = StaticLayout.Builder.obtain(texto, 0, texto.length, pTexto, w - 2 * margen)
        .setAlignment(Layout.Alignment.ALIGN_NORMAL).setLineSpacing(tam * 0.25f, 1f).build()
    val franja = capa.height + 2 * margen

    val salida = Bitmap.createBitmap(w, h + franja, Bitmap.Config.ARGB_8888)
    val cv = Canvas(salida)
    cv.drawBitmap(foto, 0f, 0f, null)
    foto.recycle()

    val grosor = w / 270f
    val pEtiqueta = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { textSize = tam * 0.9f; color = 0xFFFFFFFF.toInt() }
    // Primero las de bajo umbral (debajo), luego las que superan el umbral.
    for (d in bajo + sobre) {
        val r = RectF(d.xmin * w, d.ymin * h, d.xmax * w, d.ymax * h)
        val solida = d.score >= c.umbral
        val color = if (solida) colorClase(d.clase) else 0xFFBDBDBD.toInt()
        cv.drawRect(r, Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE; strokeWidth = if (solida) grosor else grosor * 0.6f; this.color = color
            if (!solida) pathEffect = DashPathEffect(floatArrayOf(grosor * 4, grosor * 3), 0f)
        })
        val et = "${nombres[d.clase] ?: "?"} ${(d.score * 100).roundToInt()}%"
        val anchoEt = pEtiqueta.measureText(et) + tam * 0.5f
        val altoEt = tam * 1.2f
        val x = r.left.coerceIn(0f, maxOf(0f, w - anchoEt))
        val y = (r.top - altoEt).let { if (it < 0f) r.top else it }
        cv.drawRect(x, y, x + anchoEt, y + altoEt, Paint().apply { this.color = color })
        cv.drawText(et, x + tam * 0.25f, y + altoEt * 0.8f, pEtiqueta.apply { this.color = if (solida) 0xFFFFFFFF.toInt() else 0xFF000000.toInt() })
    }

    cv.drawRect(0f, h.toFloat(), w.toFloat(), (h + franja).toFloat(), Paint().apply { color = 0xFF111111.toInt() })
    cv.save(); cv.translate(margen.toFloat(), (h + margen).toFloat()); capa.draw(cv); cv.restore()

    val nombre = "evidencia_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(fecha) + ".png"
    try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val valores = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, nombre)
                put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/DetectorRA")
            }
            val uri = ctx.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, valores)
                ?: error("MediaStore no devolvió un destino")
            ctx.contentResolver.openOutputStream(uri).use { out ->
                check(out != null && salida.compress(Bitmap.CompressFormat.PNG, 100, out)) { "No se pudo escribir" }
            }
            return "Imágenes/DetectorRA/$nombre"
        } else {
            val dir = File(ctx.getExternalFilesDir(Environment.DIRECTORY_PICTURES), "DetectorRA").apply { mkdirs() }
            val f = File(dir, nombre)
            f.outputStream().use { check(salida.compress(Bitmap.CompressFormat.PNG, 100, it)) { "No se pudo escribir" } }
            return f.absolutePath
        }
    } finally {
        salida.recycle()
    }
}
