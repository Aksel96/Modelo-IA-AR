package com.detectorra.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import androidx.exifinterface.media.ExifInterface

/** Carga un JPEG de assets y le aplica su orientación EXIF (equivale a PIL exif_transpose / APLICAR_EXIF=1). */
fun cargarAssetOrientado(ctx: Context, ruta: String): Pair<Bitmap, Int> {
    val orient = ctx.assets.open(ruta).use {
        ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
    }
    val opciones = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
    val crudo = ctx.assets.open(ruta).use { BitmapFactory.decodeStream(it, null, opciones) }
        ?: error("No se pudo decodificar $ruta")
    return aplicarOrientacionExif(crudo, orient) to orient
}

/**
 * Redimensión bilineal idéntica a tf.image.resize (método bilinear, half_pixel_centers, sin antialias), la usada
 * en el entrenamiento. Devuelve [lado*lado*3] RGB en [0,1] (orden HWC). Sin conservar proporción.
 * Lee solo las 2 filas de origen que necesita cada fila de salida (no copia la imagen completa).
 */
fun redimensionarComoTF(bmp: Bitmap, lado: Int, destino: FloatArray = FloatArray(lado * lado * 3)): FloatArray {
    val w = bmp.width; val h = bmp.height
    val escX = w.toFloat() / lado; val escY = h.toFloat() / lado
    // Pesos por columna (como compute_interpolation_weights de TF).
    val x0 = IntArray(lado); val x1 = IntArray(lado); val lx = FloatArray(lado)
    for (j in 0 until lado) {
        val enX = (j + 0.5f) * escX - 0.5f; val f = kotlin.math.floor(enX)
        x0[j] = maxOf(f.toInt(), 0); x1[j] = minOf(kotlin.math.ceil(enX).toInt(), w - 1); lx[j] = enX - f
    }
    val filaA = IntArray(w); val filaB = IntArray(w)
    var k = 0
    for (i in 0 until lado) {
        val enY = (i + 0.5f) * escY - 0.5f; val f = kotlin.math.floor(enY)
        val y0 = maxOf(f.toInt(), 0); val y1 = minOf(kotlin.math.ceil(enY).toInt(), h - 1); val ly = enY - f
        bmp.getPixels(filaA, 0, w, 0, y0, w, 1)
        bmp.getPixels(filaB, 0, w, 0, y1, w, 1)
        for (j in 0 until lado) {
            val tl = filaA[x0[j]]; val tr = filaA[x1[j]]; val bl = filaB[x0[j]]; val br = filaB[x1[j]]
            for (desp in intArrayOf(16, 8, 0)) {          // R, G, B
                val a = ((tl shr desp) and 0xFF).toFloat(); val b = ((tr shr desp) and 0xFF).toFloat()
                val c = ((bl shr desp) and 0xFF).toFloat(); val d = ((br shr desp) and 0xFF).toFloat()
                val arriba = a + (b - a) * lx[j]; val abajo = c + (d - c) * lx[j]
                destino[k++] = (arriba + (abajo - arriba) * ly) / 255f
            }
        }
    }
    return destino
}

/** Igual que [redimensionarComoTF] pero sobre un arreglo ARGB [w*h] (fotogramas de cámara). */
fun redimensionarComoTF(pix: IntArray, w: Int, h: Int, lado: Int, destino: FloatArray = FloatArray(lado * lado * 3)): FloatArray {
    val escX = w.toFloat() / lado; val escY = h.toFloat() / lado
    val x0 = IntArray(lado); val x1 = IntArray(lado); val lx = FloatArray(lado)
    for (j in 0 until lado) {
        val enX = (j + 0.5f) * escX - 0.5f; val f = kotlin.math.floor(enX)
        x0[j] = maxOf(f.toInt(), 0); x1[j] = minOf(kotlin.math.ceil(enX).toInt(), w - 1); lx[j] = enX - f
    }
    var k = 0
    for (i in 0 until lado) {
        val enY = (i + 0.5f) * escY - 0.5f; val f = kotlin.math.floor(enY)
        val a0 = maxOf(f.toInt(), 0) * w; val b0 = minOf(kotlin.math.ceil(enY).toInt(), h - 1) * w; val ly = enY - f
        for (j in 0 until lado) {
            val tl = pix[a0 + x0[j]]; val tr = pix[a0 + x1[j]]; val bl = pix[b0 + x0[j]]; val br = pix[b0 + x1[j]]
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
    return destino
}

fun aplicarOrientacionExif(bmp: Bitmap, orient: Int): Bitmap {
    val m = Matrix()
    when (orient) {
        ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.setScale(-1f, 1f)
        ExifInterface.ORIENTATION_ROTATE_180 -> m.setRotate(180f)
        ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.setScale(1f, -1f)
        ExifInterface.ORIENTATION_TRANSPOSE -> { m.setRotate(90f); m.postScale(-1f, 1f) }
        ExifInterface.ORIENTATION_ROTATE_90 -> m.setRotate(90f)
        ExifInterface.ORIENTATION_TRANSVERSE -> { m.setRotate(-90f); m.postScale(-1f, 1f) }
        ExifInterface.ORIENTATION_ROTATE_270 -> m.setRotate(-90f)
        else -> return bmp
    }
    val r = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    if (r !== bmp) bmp.recycle()
    return r
}
