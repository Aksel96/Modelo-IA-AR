package com.detectorra.app

import android.graphics.Bitmap
import android.os.Bundle
import android.os.SystemClock
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.google.ar.core.Anchor
import com.google.ar.core.Config
import com.google.ar.core.DepthPoint
import com.google.ar.core.Frame
import com.google.ar.core.HitResult
import com.google.ar.core.Plane
import com.google.ar.core.Point
import com.google.ar.core.TrackingFailureReason
import com.google.ar.core.TrackingState
import dev.romainguy.kotlin.math.Float3
import io.github.sceneview.ar.ARSceneView
import io.github.sceneview.math.Size
import io.github.sceneview.rememberEngine
import io.github.sceneview.rememberMaterialLoader
import io.github.sceneview.rememberModelLoader
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt

/**
 * Pantalla principal. Etapa 1: seguimiento espacial y anclaje (ARCore). Etapa 3: detección en vivo con el modelo
 * propio. Etapa 4: tocar un recuadro selecciona el objeto; un raycast desde su caja busca la superficie y ahí se
 * ancla un panel 3D con la ficha del catálogo, siempre orientado hacia la cámara. Etapa 5: pérdida y recuperación
 * del seguimiento, objeto seleccionado perdido, errores de carga y captura de evidencias.
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // La prueba offline de la etapa 2 se retiró el 29-nov-2026 (cumplió su función; ver app/BITACORA_APP.md).
        setContent { MaterialTheme { PantallaInicio() } }
    }
}

/** Ancho del panel en la escena (metros) y separación entre el punto anclado y el borde inferior del panel.
 *  29-nov-2026: reducidos un 30 % a petición del usuario (antes 0.28 m y 0.05 m). */
private const val ANCHO_PANEL_M = 0.196f
private const val ELEVACION_PANEL_M = 0.035f
/** Tiempo sin ver la clase seleccionada antes de avisar, y duración del aviso de seguimiento recuperado. */
private const val MS_SELECCION_PERDIDA = 2000L
private const val MS_AVISO_RECUPERADO = 3000L

/** Carga el modelo y el catálogo; si alguno falla, muestra el error en lugar de cerrar la app (req. 3.9). */
@Composable
private fun PantallaInicio() {
    val ctx = LocalContext.current
    val analizador = remember { runCatching { AnalizadorEnVivo(ctx) } }
    val catalogo = remember { runCatching { leerCatalogo(ctx) } }
    DisposableEffect(Unit) { onDispose { analizador.getOrNull()?.close() } }
    val error = when {
        analizador.isFailure -> stringResource(R.string.modelo_no_carga) to analizador.exceptionOrNull()
        catalogo.isFailure -> stringResource(R.string.catalogo_no_carga) to catalogo.exceptionOrNull()
        else -> null
    }
    if (error != null) {
        Surface(Modifier.fillMaxSize()) {
            Column(Modifier.safeDrawingPadding().padding(24.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(stringResource(R.string.app_nombre), style = MaterialTheme.typography.titleLarge)
                Text(error.first, style = MaterialTheme.typography.bodyLarge)
                Text(error.second?.toString() ?: "", style = MaterialTheme.typography.bodySmall)
            }
        }
    } else {
        PantallaRA(analizador.getOrThrow(), catalogo.getOrThrow())
    }
}

@Composable
private fun PantallaRA(analizador: AnalizadorEnVivo, catalogo: Map<Int, Ficha>) {
    val engine = rememberEngine()
    val modelLoader = rememberModelLoader(engine)
    val materialLoader = rememberMaterialLoader(engine)
    val materialMarca = remember(materialLoader) {
        materialLoader.createColorInstance(Color(0.10f, 0.55f, 1.0f, 1.0f))
    }
    val ctx = LocalContext.current
    val alcance = rememberCoroutineScope()
    val nombres = remember(catalogo) { catalogo.mapValues { it.value.nombre } }

    // Último fotograma de ARCore. Se guarda fuera del estado de Compose (cambia en cada fotograma).
    val frameActual = remember { arrayOfNulls<Frame>(1) }
    var ancla by remember { mutableStateOf<Anchor?>(null) }
    var falloSeguimiento by remember { mutableStateOf<TrackingFailureReason?>(null) }
    var rastreando by remember { mutableStateOf(false) }
    var seguimientoPerdido by remember { mutableStateOf(false) }    // se perdió después de haber rastreado
    var recuperadoHasta by remember { mutableStateOf(0L) }
    var hayPlanos by remember { mutableStateOf(false) }
    var aviso by remember { mutableStateOf<String?>(null) }
    var estadoAncla by remember { mutableStateOf("-") }

    // ---- Etapa 3: detección en vivo
    var reconociendo by remember { mutableStateOf(true) }
    var umbral by remember { mutableFloatStateOf(analizador.cfg.umbralScore) }
    var cajas by remember { mutableStateOf<List<CajaVista>>(emptyList()) }
    var hayBajoUmbral by remember { mutableStateOf(false) }
    var estadistica by remember { mutableStateOf("") }
    val control = remember { object { var tUltimo = 0L; var umbralUsado = -1f; var fps = 0.0; var resolucion = "" } }

    // ---- Etapa 4: selección y panel
    val bitmaps = remember { mutableMapOf<Int, Bitmap>() }
    var clasePanel by remember { mutableStateOf<Int?>(null) }       // clase del panel anclado
    var seleccion by remember { mutableStateOf<Deteccion?>(null) }   // última selección (para el mensaje)
    var pendiente by remember { mutableStateOf<Int?>(null) }        // clase esperando que se toque una superficie
    var tSeleccion by remember { mutableStateOf(0L) }
    var msColocacion by remember { mutableStateOf<Long?>(null) }
    var limiteSuperior by remember { mutableFloatStateOf(0f) }      // borde inferior del recuadro de información

    // ---- Etapa 5: objeto seleccionado perdido y evidencias
    var ultimaVezVista by remember { mutableStateOf(0L) }
    var seleccionPerdida by remember { mutableStateOf(false) }
    var guardando by remember { mutableStateOf(false) }
    var verTecnico by remember { mutableStateOf(true) }   // línea técnica (resolución, latencias, FPS, ancla)

    fun bitmapPanel(clase: Int): Bitmap = bitmaps.getOrPut(clase) {
        dibujarFicha(catalogo.getValue(clase), colorClase(clase),
            ctx.getString(R.string.titulo_funcion), ctx.getString(R.string.titulo_caracteristicas))
    }

    fun quitarPanel() {
        ancla?.detach()
        ancla = null
        clasePanel = null
        estadoAncla = "-"
        msColocacion = null
    }

    fun colocar(hit: HitResult, clase: Int) {
        val habiaPanel = ancla != null
        ancla?.detach()                                  // un solo panel: el nuevo reemplaza al anterior
        ancla = hit.createAnchor()
        clasePanel = clase
        pendiente = null
        msColocacion = (SystemClock.elapsedRealtime() - tSeleccion)
        val nombre = catalogo[clase]?.nombre ?: "?"
        aviso = ctx.getString(if (habiaPanel) R.string.panel_reemplazado else R.string.panel_colocado, nombre)
    }

    Box(Modifier.fillMaxSize()) {
        ARSceneView(
            modifier = Modifier.fillMaxSize(),
            engine = engine,
            modelLoader = modelLoader,
            materialLoader = materialLoader,
            planeRenderer = true,
            sessionConfiguration = { session, config ->
                // Depth API (el moto g34 5G la admite): permite el raycast cuando no hay un plano detectado.
                config.depthMode =
                    if (session.isDepthModeSupported(Config.DepthMode.AUTOMATIC)) Config.DepthMode.AUTOMATIC
                    else Config.DepthMode.DISABLED
                config.planeFindingMode = Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL
            },
            // NONE = sin fallo: no debe quedar un mensaje fijo de "recuperado" (eso se gestiona abajo).
            onTrackingFailureChanged = { razon -> falloSeguimiento = razon?.takeIf { it != TrackingFailureReason.NONE } },
            onSessionUpdated = { session, frame ->
                frameActual[0] = frame
                val ahora = SystemClock.elapsedRealtime()

                // Pérdida y recuperación del seguimiento de la cámara (req. 3.6).
                val rastreaAhora = frame.camera.trackingState == TrackingState.TRACKING
                if (rastreando && !rastreaAhora) seguimientoPerdido = true
                if (seguimientoPerdido && rastreaAhora) { seguimientoPerdido = false; recuperadoHasta = ahora + MS_AVISO_RECUPERADO }
                rastreando = rastreaAhora

                if (!hayPlanos) {
                    hayPlanos = session.getAllTrackables(Plane::class.java)
                        .any { it.trackingState == TrackingState.TRACKING }
                }
                ancla?.let { a ->
                    estadoAncla = a.trackingState.name
                    // STOPPED: ARCore ya no recuperará esta ancla; se quita el panel y se avisa.
                    if (a.trackingState == TrackingState.STOPPED) { quitarPanel(); aviso = ctx.getString(R.string.panel_perdido) }
                }

                if (reconociendo) {
                    // Enviar el fotograma de CPU al hilo de inferencia (si está libre; si no, se descarta).
                    if (analizador.libre()) {
                        try {
                            frame.acquireCameraImage().use { img ->
                                control.resolucion = "${img.width}×${img.height}"
                                analizador.enviar(CuadroYuv.copiar(img), rotacionImagen(frame))
                            }
                        } catch (_: Exception) {
                            // NotYetAvailable / ResourceExhausted: se intenta en el siguiente fotograma.
                        }
                    }
                    // Mostrar el resultado más reciente, transformado con el fotograma actual.
                    val res = analizador.ultimo.get()
                    if (res != null && (res.tFin != control.tUltimo || umbral != control.umbralUsado)) {
                        if (res.tFin != control.tUltimo && control.tUltimo != 0L) {
                            val inst = 1e9 / (res.tFin - control.tUltimo)
                            control.fps = if (control.fps == 0.0) inst else 0.8 * control.fps + 0.2 * inst
                        }
                        control.tUltimo = res.tFin; control.umbralUsado = umbral
                        cajas = aVista(frame, res, umbral)
                        hayBajoUmbral = cajas.isEmpty() && res.dets.isNotEmpty()
                        estadistica = "%s · conversión %.0f ms · inferencia %.0f ms · total %.0f ms · %.1f FPS".format(
                            control.resolucion, res.msConversion, res.msInferencia, res.msTotal, control.fps)
                    }
                    // Objeto seleccionado: ¿se sigue detectando su clase?
                    val sel = seleccion
                    if (sel != null) {
                        if (cajas.any { it.det.clase == sel.clase }) ultimaVezVista = ahora
                        seleccionPerdida = ahora - ultimaVezVista > MS_SELECCION_PERDIDA
                    }
                } else seleccionPerdida = false
            },
        ) {
            val a = ancla
            val clase = clasePanel
            if (a != null && clase != null) {
                AnchorNode(anchor = a) {
                    // Marca pequeña en el punto anclado (superficie del objeto) y, encima, el panel con la ficha.
                    CubeNode(size = Size(0.015f, 0.015f, 0.015f), materialInstance = materialMarca)
                    val bmp = bitmapPanel(clase)
                    val alto = ANCHO_PANEL_M * bmp.height / bmp.width
                    BillboardNode(
                        bitmap = bmp,
                        widthMeters = ANCHO_PANEL_M,
                        heightMeters = alto,
                        position = Float3(0f, ELEVACION_PANEL_M + alto / 2f, 0f),
                        // Siempre de frente a la cámara: posición de la cámara de ARCore en el mundo.
                        cameraPositionProvider = {
                            frameActual[0]?.camera?.pose?.let { Float3(it.tx(), it.ty(), it.tz()) } ?: Float3(0f)
                        },
                    )
                }
            }
        }

        // Cajas de detección sobre la vista de cámara.
        val medidorTexto = rememberTextMeasurer()
        Canvas(Modifier.fillMaxSize()) {
            if (!reconociendo) return@Canvas
            for (c in cajas) {
                val color = Color(colorClase(c.det.clase))
                drawRect(color, Offset(c.izq, c.arriba), androidx.compose.ui.geometry.Size(c.der - c.izq, c.abajo - c.arriba),
                    style = Stroke(width = 6f))
                val texto = "${nombres[c.det.clase] ?: "?"} ${(c.det.score * 100).roundToInt()}%"
                val medida = medidorTexto.measure(texto, TextStyle(color = Color.White, fontSize = 14.sp))
                val anchoEt = medida.size.width + 12f; val altoEt = medida.size.height.toFloat()
                // Etiqueta encima de la caja; si quedaría bajo el recuadro de información, va dentro de la caja.
                var y = c.arriba - altoEt
                if (y < limiteSuperior) y = maxOf(c.arriba, limiteSuperior)
                val x = c.izq.coerceIn(0f, maxOf(0f, size.width - anchoEt))
                drawRect(color, Offset(x, y), androidx.compose.ui.geometry.Size(anchoEt, altoEt))
                drawText(medida, topLeft = Offset(x + 6f, y))
            }
        }

        // Capa de toques: seleccionar un recuadro (o, si falta superficie, tocar una superficie cercana).
        Box(
            Modifier
                .fillMaxSize()
                .pointerInput(Unit) {
                    detectTapGestures { pos ->
                        val frame = frameActual[0]
                        if (frame == null || frame.camera.trackingState != TrackingState.TRACKING) {
                            aviso = ctx.getString(R.string.buscando_superficies)
                            return@detectTapGestures
                        }
                        val tocada = cajas
                            .filter { pos.x in it.izq..it.der && pos.y in it.arriba..it.abajo }
                            .minByOrNull { (it.der - it.izq) * (it.abajo - it.arriba) }   // la más pequeña
                        when {
                            tocada != null -> {
                                tSeleccion = SystemClock.elapsedRealtime()
                                seleccion = tocada.det
                                ultimaVezVista = tSeleccion; seleccionPerdida = false
                                val hit = raycastCaja(frame, tocada)
                                if (hit != null) colocar(hit, tocada.det.clase)
                                else { pendiente = tocada.det.clase; aviso = ctx.getString(R.string.sin_superficie) }
                            }
                            pendiente != null -> {
                                val hit = raycastValido(frame, pos.x, pos.y)
                                if (hit != null) colocar(hit, pendiente!!)
                                else aviso = ctx.getString(R.string.toque_fuera_superficie)
                            }
                            else -> aviso = ctx.getString(R.string.instruccion_seleccionar)
                        }
                    }
                }
        )

        // Interfaz superpuesta.
        Column(
            Modifier
                .fillMaxSize()
                .safeDrawingPadding()
                .padding(12.dp),
            verticalArrangement = Arrangement.SpaceBetween,
        ) {
            Surface(
                color = Color(0xCC000000), contentColor = Color.White, shape = MaterialTheme.shapes.medium,
                modifier = Modifier.onGloballyPositioned { limiteSuperior = it.boundsInRoot().bottom },
            ) {
                Column(Modifier.padding(12.dp)) {
                    Text(stringResource(R.string.app_nombre), style = MaterialTheme.typography.titleMedium)
                    val estado = when {
                        falloSeguimiento != null -> textoFallo(falloSeguimiento!!)
                        seguimientoPerdido -> stringResource(
                            if (ancla != null) R.string.seguimiento_perdido else R.string.buscando_superficies)
                        !rastreando || !hayPlanos -> stringResource(R.string.buscando_superficies)
                        SystemClock.elapsedRealtime() < recuperadoHasta -> stringResource(R.string.seguimiento_recuperado)
                        pendiente != null -> stringResource(R.string.sin_superficie)
                        else -> stringResource(R.string.instruccion_seleccionar)
                    }
                    Text(estado, style = MaterialTheme.typography.bodyMedium)
                    if (reconociendo) {
                        Text(stringResource(R.string.contador, cajas.size), style = MaterialTheme.typography.bodyMedium)
                        when {
                            hayBajoUmbral -> Text(stringResource(R.string.confianza_baja, (umbral * 100).roundToInt()),
                                style = MaterialTheme.typography.bodySmall)
                            cajas.isEmpty() && estadistica.isNotEmpty() -> Text(stringResource(R.string.sin_detecciones),
                                style = MaterialTheme.typography.bodySmall)
                        }
                        if (verTecnico && estadistica.isNotEmpty()) Text(estadistica, style = MaterialTheme.typography.labelSmall)
                    }
                    seleccion?.let { s ->
                        Text(stringResource(R.string.seleccionado, catalogo[s.clase]?.nombre ?: "?", (s.score * 100).roundToInt()),
                            style = MaterialTheme.typography.bodySmall)
                        if (seleccionPerdida) Text(stringResource(R.string.seleccion_perdida), style = MaterialTheme.typography.bodySmall)
                    }
                    aviso?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
                    if (verTecnico) {
                        val lineaAncla = stringResource(R.string.estado_ancla, estadoAncla) +
                            (msColocacion?.let { " · " + stringResource(R.string.tiempo_colocacion, it.toInt()) } ?: "")
                        Text(lineaAncla, style = MaterialTheme.typography.labelSmall)
                    }
                }
            }
            Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
                Surface(color = Color(0xCC000000), contentColor = Color.White, shape = MaterialTheme.shapes.medium) {
                    Column(Modifier.padding(horizontal = 12.dp, vertical = 4.dp)) {
                        Text(stringResource(R.string.umbral_valor, (umbral * 100).roundToInt()),
                            style = MaterialTheme.typography.labelMedium)
                        Slider(
                            value = umbral, onValueChange = { umbral = (it * 20).roundToInt() / 20f },
                            valueRange = analizador.cfg.umbralMin..analizador.cfg.umbralMax,
                        )
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = {
                        reconociendo = !reconociendo
                        if (!reconociendo) { cajas = emptyList(); estadistica = ""; control.fps = 0.0; control.tUltimo = 0L }
                    }) { Text(stringResource(if (reconociendo) R.string.boton_detener else R.string.boton_iniciar)) }
                    // Evidencia: el último fotograma analizado con sus detecciones y datos (3.10).
                    Button(enabled = !guardando, onClick = {
                        val res = analizador.ultimo.get()
                        if (res == null || !reconociendo) { aviso = ctx.getString(R.string.sin_resultado_evidencia); return@Button }
                        val contexto = ContextoEvidencia(umbral, analizador.sha256Modelo,
                            clasePanel?.let { catalogo[it]?.nombre }, estadoAncla, msColocacion, control.fps,
                            analizador.resumenLatencias())
                        guardando = true
                        alcance.launch {
                            val r = withContext(Dispatchers.IO) { runCatching { guardarEvidencia(ctx, res, contexto, nombres) } }
                            aviso = r.fold({ ctx.getString(R.string.evidencia_guardada, it) }, { ctx.getString(R.string.error_guardar) })
                            guardando = false
                        }
                    }) { Text(stringResource(R.string.boton_capturar)) }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = { verTecnico = !verTecnico }) {
                        Text(stringResource(if (verTecnico) R.string.boton_ocultar_tecnico else R.string.boton_mostrar_tecnico))
                    }
                    if (ancla != null) {
                        Button(onClick = { quitarPanel(); aviso = ctx.getString(R.string.panel_eliminado) }) {
                            Text(stringResource(R.string.boton_eliminar))
                        }
                    }
                }
                Text(
                    stringResource(R.string.aviso_arcore),
                    color = Color.White,
                    style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier.padding(top = 8.dp),
                )
            }
        }
    }
}

/** Primer resultado del raycast de ARCore en (x, y) que sea una superficie útil para anclar. */
private fun raycastValido(frame: Frame, x: Float, y: Float): HitResult? =
    frame.hitTest(x, y).firstOrNull { h ->
        when (val t = h.trackable) {
            is Plane -> t.isPoseInPolygon(h.hitPose)
            is DepthPoint -> true                                  // profundidad (Depth API)
            is Point -> t.orientationMode == Point.OrientationMode.ESTIMATED_SURFACE_NORMAL
            else -> false
        }
    }

/**
 * Raycast desde la caja seleccionada: primero el centro; si no hay superficie, puntos más abajo dentro de la caja
 * (la base del objeto suele tocar la mesa) y a los lados del centro.
 */
private fun raycastCaja(frame: Frame, c: CajaVista): HitResult? {
    val cx = (c.izq + c.der) / 2f; val alto = c.abajo - c.arriba; val ancho = c.der - c.izq
    val puntos = listOf(
        cx to c.arriba + 0.50f * alto,
        cx to c.arriba + 0.75f * alto,
        cx to c.arriba + 0.92f * alto,
        c.izq + 0.25f * ancho to c.arriba + 0.50f * alto,
        c.izq + 0.75f * ancho to c.arriba + 0.50f * alto,
    )
    for ((x, y) in puntos) raycastValido(frame, x, y)?.let { return it }
    return null
}

@Composable
private fun textoFallo(razon: TrackingFailureReason): String = stringResource(
    when (razon) {
        TrackingFailureReason.INSUFFICIENT_LIGHT -> R.string.causa_poca_luz
        TrackingFailureReason.EXCESSIVE_MOTION -> R.string.causa_movimiento
        TrackingFailureReason.INSUFFICIENT_FEATURES -> R.string.causa_sin_textura
        TrackingFailureReason.CAMERA_UNAVAILABLE -> R.string.causa_camara
        TrackingFailureReason.BAD_STATE -> R.string.error_seguimiento
        TrackingFailureReason.NONE -> R.string.seguimiento_recuperado
    }
)
