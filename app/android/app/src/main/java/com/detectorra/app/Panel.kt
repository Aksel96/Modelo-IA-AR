package com.detectorra.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import org.json.JSONObject

/** Ficha descriptiva de una categoría (catalogo.json, req. 3.8). */
data class Ficha(
    val indiceModelo: Int, val nombre: String, val descripcion: String,
    val funcionPrincipal: String, val caracteristicas: List<String>,
)

/** Lee el catálogo completo, indexado por el índice de clase del modelo (1..N; 0 = fondo). */
fun leerCatalogo(ctx: Context): Map<Int, Ficha> {
    val arr = JSONObject(ctx.assets.open("catalogo.json").bufferedReader().readText()).getJSONArray("categorias")
    return (0 until arr.length()).associate { i ->
        val c = arr.getJSONObject(i)
        val car = c.getJSONArray("caracteristicas")
        c.getInt("indice_modelo") to Ficha(
            c.getInt("indice_modelo"), c.getString("nombre"), c.getString("descripcion"),
            c.getString("funcion_principal"), (0 until car.length()).map { car.getString(it) },
        )
    }
}

/**
 * Dibuja la ficha como imagen para el panel 3D (BillboardNode). El ancho es fijo en píxeles; el alto depende del
 * texto. El panel se escala en metros en la escena, así que la resolución solo afecta a la nitidez.
 */
fun dibujarFicha(ficha: Ficha, colorClase: Int, tituloFuncion: String, tituloCaracteristicas: String): Bitmap {
    val ancho = 900
    val margen = 44f
    val anchoTexto = (ancho - 2 * margen).toInt()

    fun pintura(tam: Float, negrita: Boolean, color: Int) = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = tam; this.color = color
        typeface = if (negrita) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
    }
    fun bloque(texto: String, p: TextPaint, sangria: Int = 0) =
        StaticLayout.Builder.obtain(texto, 0, texto.length, p, anchoTexto - sangria)
            .setAlignment(Layout.Alignment.ALIGN_NORMAL).setLineSpacing(4f, 1f).build()

    val oscuro = 0xFF1B1B1F.toInt()
    val titulo = bloque(ficha.nombre, pintura(58f, true, 0xFFFFFFFF.toInt()))
    val desc = bloque(ficha.descripcion, pintura(32f, false, oscuro))
    val hFun = bloque(tituloFuncion, pintura(36f, true, colorClase))
    val funcion = bloque(ficha.funcionPrincipal, pintura(32f, false, oscuro))
    val hCar = bloque(tituloCaracteristicas, pintura(36f, true, colorClase))
    val sangria = 34
    val vinetas = ficha.caracteristicas.map { bloque(it, pintura(31f, false, oscuro), sangria) }

    val altoCabecera = titulo.height + 2 * 30f
    val sep = 22f
    val alto = (altoCabecera + margen + desc.height + 2 * sep + hFun.height + 8 + funcion.height + 2 * sep +
            hCar.height + 8 + vinetas.sumOf { it.height + 10 } + margen).toInt()

    val bmp = Bitmap.createBitmap(ancho, alto, Bitmap.Config.ARGB_8888)
    val c = Canvas(bmp)
    val radio = 36f
    // Fondo claro semiopaco y cabecera con el color de la clase (mismo color que su caja en pantalla).
    c.drawRoundRect(RectF(0f, 0f, ancho.toFloat(), alto.toFloat()), radio, radio,
        Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xF2FFFFFF.toInt() })
    c.save()
    c.clipRect(0f, 0f, ancho.toFloat(), altoCabecera)
    c.drawRoundRect(RectF(0f, 0f, ancho.toFloat(), altoCabecera + radio), radio, radio,
        Paint(Paint.ANTI_ALIAS_FLAG).apply { color = colorClase })
    c.restore()

    var y = 30f
    fun dibujar(l: StaticLayout, x: Float = margen) { c.save(); c.translate(x, y); l.draw(c); c.restore(); y += l.height }
    // Texto de la cabecera con sombra para que se lea sobre colores claros (moneda: amarillo).
    titulo.paint.setShadowLayer(6f, 0f, 2f, 0x99000000.toInt())
    dibujar(titulo)
    y = altoCabecera + margen
    dibujar(desc); y += 2 * sep
    dibujar(hFun); y += 8
    dibujar(funcion); y += 2 * sep
    dibujar(hCar); y += 8
    val punto = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = colorClase }
    for (v in vinetas) {
        c.drawCircle(margen + 10f, y + 20f, 8f, punto)
        dibujar(v, margen + sangria); y += 10
    }
    return bmp
}
