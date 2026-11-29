package com.detectorra.app

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import kotlin.math.abs

/** ¿Hay imágenes de prueba? Solo existen en el APK de depuración (src/debug/assets/pruebas, fuera de git). */
fun hayPruebasOffline(ctx: Context): Boolean = runCatching { ctx.assets.open("pruebas/referencia.json").close() }.isSuccess

private data class Comparacion(val iouMin: Float, val dScoreMax: Float, val ok: Boolean)

private data class ResultadoImagen(
    val archivo: String, val exif: Int, val vista: Bitmap, val app: List<Deteccion>, val ref: List<Deteccion>,
    val cmpApp: Comparacion, val cmpTensor: Comparacion, val dPixelMedio: Float, val dPixelMax: Float,
    val msPre: Double, val msInferencia: Double,
) { val ok get() = cmpApp.ok }

/** Criterio fijado antes de ver resultados: mismas detecciones (número), IoU ≥ 0.90, |Δscore| ≤ 0.05. */
private fun comparar(app: List<Deteccion>, ref: List<Deteccion>): Comparacion {
    var iouMin = 1f; var dMax = 0f
    for (r in ref) {
        val mejor = app.filter { it.clase == r.clase }.maxByOrNull { Detector.iou(it, r) }
        if (mejor == null) { iouMin = 0f; dMax = 1f } else {
            iouMin = minOf(iouMin, Detector.iou(mejor, r)); dMax = maxOf(dMax, abs(mejor.score - r.score))
        }
    }
    return Comparacion(iouMin, dMax, app.size == ref.size && iouMin >= 0.90f && dMax <= 0.05f)
}

private fun leerTensor(ctx: Context, ruta: String): FloatArray {
    val b = ctx.assets.open(ruta).use { it.readBytes() }
    return FloatArray(b.size / 4).also {
        java.nio.ByteBuffer.wrap(b).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it)
    }
}

private data class ResumenPrueba(val shaOk: Boolean, val sha: String, val resultados: List<ResultadoImagen>)

private fun detsDeJson(arr: org.json.JSONArray) = (0 until arr.length()).map { k ->
    val d = arr.getJSONObject(k); val c = d.getJSONArray("caja_yxyx")
    Deteccion(d.getInt("clase"), d.getDouble("score").toFloat(), c.getDouble(0).toFloat(), c.getDouble(1).toFloat(),
        c.getDouble(2).toFloat(), c.getDouble(3).toFloat())
}

/** Etapa 2: compara la inferencia del teléfono con la referencia de Python (app/herramientas/referencia_offline.py). */
private fun ejecutarPrueba(ctx: Context): ResumenPrueba {
    val ref = JSONObject(ctx.assets.open("pruebas/referencia.json").bufferedReader().readText())
    Detector(ctx).use { det ->
        val resultados = ref.getJSONArray("imagenes").let { arr ->
            (0 until arr.length()).map { k ->
                val im = arr.getJSONObject(k)
                val (bmp, exif) = cargarAssetOrientado(ctx, "pruebas/" + im.getString("archivo"))
                // Preprocesado (redimensión + normalización) y latencia de inferencia: 3 de calentamiento + 10 medidas.
                val t0 = SystemClock.elapsedRealtimeNanos(); det.preprocesar(bmp)
                val msPre = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
                repeat(3) { det.inferir() }
                val tiempos = (1..10).map {
                    val t = SystemClock.elapsedRealtimeNanos(); det.inferir(); (SystemClock.elapsedRealtimeNanos() - t) / 1e6
                }.sorted()
                val app = det.posprocesar()
                val tensorApp = det.entradaActual()
                val refDets = detsDeJson(im.getJSONArray("detecciones"))
                // Control: el tensor exacto de Python en el modelo del teléfono (aísla el modelo del preprocesado).
                val tensorPy = leerTensor(ctx, "pruebas/" + im.getString("archivo").substringBeforeLast('.') + ".bin")
                det.cargarEntrada(tensorPy); det.inferir()
                val conTensorPy = det.posprocesar()
                var suma = 0.0; var dMaxPx = 0f
                for (i in tensorPy.indices) { val d = abs(tensorPy[i] - tensorApp[i]); suma += d; if (d > dMaxPx) dMaxPx = d }
                val vista = Bitmap.createScaledBitmap(bmp, 720, 720 * bmp.height / bmp.width, true)
                bmp.recycle()
                ResultadoImagen(im.getString("archivo"), exif, vista, app, refDets, comparar(app, refDets),
                    comparar(conTensorPy, refDets), (suma / tensorPy.size).toFloat() * 255f, dMaxPx * 255f,
                    msPre, tiempos[tiempos.size / 2])
            }
        }
        val shaEsperado = ref.getString("modelo_sha256")
        return ResumenPrueba(det.sha256Modelo == shaEsperado && det.sha256Modelo == det.cfg.sha256, det.sha256Modelo, resultados)
    }
}

@Composable
fun PantallaPruebaOffline(alVolver: () -> Unit) {
    val ctx = LocalContext.current
    var resumen by remember { mutableStateOf<ResumenPrueba?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(Unit) {
        runCatching { withContext(Dispatchers.Default) { ejecutarPrueba(ctx.applicationContext) } }
            .onSuccess { resumen = it }.onFailure { error = it.toString() }
    }
    val etiquetas = remember { runCatching { ctx.assets.open(ConfigInferencia.leer(ctx).archivoEtiquetas).bufferedReader().readLines() }.getOrDefault(emptyList()) }
    Surface(Modifier.fillMaxSize()) {
        LazyColumn(Modifier.safeDrawingPadding().padding(12.dp)) {
            item {
                Text("Etapa 2: inferencia offline", style = MaterialTheme.typography.titleLarge)
                Button(onClick = alVolver) { Text("Volver a la cámara") }
                when {
                    error != null -> Text("Error: $error", color = Color.Red)
                    resumen == null -> Text("Procesando imágenes de prueba…")
                    else -> {
                        val r = resumen!!
                        val okTodas = r.resultados.all { it.ok }
                        Text("Modelo SHA256 ${r.sha.take(12)}… ${if (r.shaOk) "coincide" else "NO coincide"} con la referencia")
                        Text(
                            "Coincidencia con Python: ${r.resultados.count { it.ok }}/${r.resultados.size} " +
                                "(criterio: mismas detecciones, IoU ≥ 0.90, |Δscore| ≤ 0.05)",
                            color = if (okTodas) Color(0xFF2E7D32) else Color(0xFFC62828),
                        )
                        Text("Control con el tensor exacto de Python: ${r.resultados.count { it.cmpTensor.ok }}/${r.resultados.size}")
                        Text("Latencia de inferencia (mediana): " +
                            r.resultados.joinToString(" / ") { "%.0f".format(it.msInferencia) } + " ms")
                    }
                }
                Spacer(Modifier.height(8.dp))
            }
            items(resumen?.resultados ?: emptyList()) { res ->
                Card(Modifier.fillMaxWidth().padding(vertical = 6.dp)) {
                    Column(Modifier.padding(8.dp)) {
                        Text("${res.archivo}  (EXIF ${res.exif})  ${if (res.ok) "✓ coincide" else "✗ difiere"}",
                            style = MaterialTheme.typography.titleSmall)
                        Image(
                            bitmap = res.vista.asImageBitmap(), contentDescription = res.archivo,
                            contentScale = ContentScale.FillBounds,
                            modifier = Modifier.fillMaxWidth().aspectRatio(res.vista.width.toFloat() / res.vista.height)
                                .drawWithContent {
                                    drawContent()
                                    fun caja(d: Deteccion, color: Color, grosor: Float) = drawRect(
                                        color, Offset(d.xmin * size.width, d.ymin * size.height),
                                        Size((d.xmax - d.xmin) * size.width, (d.ymax - d.ymin) * size.height),
                                        style = Stroke(grosor),
                                    )
                                    res.ref.forEach { caja(it, Color.Yellow, 10f) }
                                    res.app.forEach { caja(it, Color.Cyan, 4f) }
                                },
                        )
                        Text("Amarillo: Python · Cian: teléfono", style = MaterialTheme.typography.labelSmall)
                        Text("Teléfono: " + res.app.joinToString { "${etiquetas.getOrElse(it.clase) { "?" }} %.2f".format(it.score) })
                        Text("Python:   " + res.ref.joinToString { "${etiquetas.getOrElse(it.clase) { "?" }} %.2f".format(it.score) })
                        Text("App: IoU mínima %.3f · |Δscore| máx %.3f".format(res.cmpApp.iouMin, res.cmpApp.dScoreMax),
                            style = MaterialTheme.typography.bodySmall)
                        Text("Tensor de Python: IoU mínima %.3f · |Δscore| máx %.4f %s".format(
                            res.cmpTensor.iouMin, res.cmpTensor.dScoreMax, if (res.cmpTensor.ok) "✓" else "✗"),
                            style = MaterialTheme.typography.bodySmall)
                        Text("Entrada app vs Python: Δ píxel medio %.2f · máx %.1f (escala 0–255)"
                            .format(res.dPixelMedio, res.dPixelMax), style = MaterialTheme.typography.bodySmall)
                        Text("Preprocesado %.0f ms · inferencia %.0f ms".format(res.msPre, res.msInferencia),
                            style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
        }
    }
}
