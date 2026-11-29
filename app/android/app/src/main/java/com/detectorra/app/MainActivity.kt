package com.detectorra.app

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.material3.Slider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.google.ar.core.Anchor
import com.google.ar.core.Config
import com.google.ar.core.DepthPoint
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Point
import com.google.ar.core.TrackingFailureReason
import com.google.ar.core.TrackingState
import io.github.sceneview.ar.ARSceneView
import io.github.sceneview.math.Size
import io.github.sceneview.rememberEngine
import io.github.sceneview.rememberMaterialLoader
import io.github.sceneview.rememberModelLoader

/**
 * Etapa 1 (prueba de viabilidad, precaución 12 del enunciado): seguimiento espacial con ARCore, detección de
 * superficies y un anclaje real con un elemento virtual genérico (cubo). Todavía sin modelo de IA.
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val conPruebas = hayPruebasOffline(this)
        setContent {
            MaterialTheme {
                var enPrueba by remember { mutableStateOf(false) }
                if (enPrueba) PantallaPruebaOffline(alVolver = { enPrueba = false })
                else PantallaViabilidad(alAbrirPrueba = if (conPruebas) ({ enPrueba = true }) else null)
            }
        }
    }
}

@Composable
private fun PantallaViabilidad(alAbrirPrueba: (() -> Unit)?) {
    val engine = rememberEngine()
    val modelLoader = rememberModelLoader(engine)
    val materialLoader = rememberMaterialLoader(engine)
    val materialCubo = remember(materialLoader) {
        materialLoader.createColorInstance(Color(0.10f, 0.55f, 1.0f, 1.0f))
    }

    // Último fotograma de ARCore. Se guarda fuera del estado de Compose (cambia en cada fotograma).
    val frameActual = remember { arrayOfNulls<Frame>(1) }
    var ancla by remember { mutableStateOf<Anchor?>(null) }
    var falloSeguimiento by remember { mutableStateOf<TrackingFailureReason?>(null) }
    var rastreando by remember { mutableStateOf(false) }
    var hayPlanos by remember { mutableStateOf(false) }
    var aviso by remember { mutableStateOf<Int?>(null) }
    var estadoAncla by remember { mutableStateOf("-") }

    // ---- Etapa 3: detección en vivo
    val ctx = LocalContext.current
    val analizador = remember { AnalizadorEnVivo(ctx) }
    DisposableEffect(Unit) { onDispose { analizador.close() } }
    val nombres = remember { nombresCatalogo(ctx) }
    var reconociendo by remember { mutableStateOf(true) }
    var umbral by remember { mutableFloatStateOf(analizador.cfg.umbralScore) }
    var cajas by remember { mutableStateOf<List<CajaVista>>(emptyList()) }
    var hayBajoUmbral by remember { mutableStateOf(false) }
    var estadistica by remember { mutableStateOf("") }
    val control = remember { object { var tUltimo = 0L; var umbralUsado = -1f; var fps = 0.0; var resolucion = "" } }

    Box(Modifier.fillMaxSize()) {
        ARSceneView(
            modifier = Modifier.fillMaxSize(),
            engine = engine,
            modelLoader = modelLoader,
            materialLoader = materialLoader,
            planeRenderer = true,
            sessionConfiguration = { session, config ->
                // Depth API (el moto g34 5G la admite): mejora el raycast cuando no hay un plano detectado.
                config.depthMode =
                    if (session.isDepthModeSupported(Config.DepthMode.AUTOMATIC)) Config.DepthMode.AUTOMATIC
                    else Config.DepthMode.DISABLED
                config.planeFindingMode = Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL
            },
            onTrackingFailureChanged = { razon -> falloSeguimiento = razon },
            onSessionUpdated = { session, frame ->
                frameActual[0] = frame
                rastreando = frame.camera.trackingState == TrackingState.TRACKING
                if (!hayPlanos) {
                    hayPlanos = session.getAllTrackables(Plane::class.java)
                        .any { it.trackingState == TrackingState.TRACKING }
                }
                ancla?.let { estadoAncla = it.trackingState.name }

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
                }
            },
        ) {
            ancla?.let { a ->
                AnchorNode(anchor = a) {
                    CubeNode(size = Size(0.10f, 0.10f, 0.10f), materialInstance = materialCubo)
                }
            }
        }

        // Cajas de detección sobre la vista de cámara (solo visualización; el panel anclado es la etapa 4).
        val medidorTexto = rememberTextMeasurer()
        Canvas(Modifier.fillMaxSize()) {
            if (!reconociendo) return@Canvas
            for (c in cajas) {
                val color = coloresClase[(c.det.clase - 1).coerceIn(0, coloresClase.size - 1)]
                drawRect(color, Offset(c.izq, c.arriba), androidx.compose.ui.geometry.Size(c.der - c.izq, c.abajo - c.arriba),
                    style = Stroke(width = 6f))
                val texto = "${nombres[c.det.clase] ?: "?"} ${(c.det.score * 100).roundToInt()}%"
                val medida = medidorTexto.measure(texto, TextStyle(color = Color.White, fontSize = 14.sp))
                val y = (c.arriba - medida.size.height).coerceAtLeast(0f)
                drawRect(color, Offset(c.izq, y), androidx.compose.ui.geometry.Size(medida.size.width + 12f, medida.size.height.toFloat()))
                drawText(medida, topLeft = Offset(c.izq + 6f, y))
            }
        }

        // Capa de toques: raycast (hitTest) de ARCore desde el punto tocado.
        Box(
            Modifier
                .fillMaxSize()
                .pointerInput(Unit) {
                    detectTapGestures { pos ->
                        val frame = frameActual[0]
                        if (frame == null || frame.camera.trackingState != TrackingState.TRACKING) {
                            aviso = R.string.buscando_superficies
                            return@detectTapGestures
                        }
                        val hit = frame.hitTest(pos.x, pos.y).firstOrNull { h ->
                            when (val t = h.trackable) {
                                is Plane -> t.isPoseInPolygon(h.hitPose)
                                is DepthPoint -> true
                                is Point -> t.orientationMode == Point.OrientationMode.ESTIMATED_SURFACE_NORMAL
                                else -> false
                            }
                        }
                        if (hit == null) {
                            aviso = R.string.toque_fuera_superficie
                        } else {
                            val habiaAncla = ancla != null
                            ancla?.detach()                       // un solo panel: el nuevo reemplaza al anterior
                            ancla = hit.createAnchor()
                            aviso = if (habiaAncla) R.string.panel_prueba_reemplazado else R.string.panel_prueba_colocado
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
            Surface(color = Color(0xCC000000), contentColor = Color.White, shape = MaterialTheme.shapes.medium) {
                Column(Modifier.padding(12.dp)) {
                    Text(stringResource(R.string.etapa3_titulo), style = MaterialTheme.typography.titleMedium)
                    val estado = when {
                        falloSeguimiento != null -> textoFallo(falloSeguimiento!!)
                        !rastreando || !hayPlanos -> stringResource(R.string.buscando_superficies)
                        else -> stringResource(R.string.etapa1_instruccion)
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
                        if (estadistica.isNotEmpty()) Text(estadistica, style = MaterialTheme.typography.labelSmall)
                    }
                    aviso?.let { Text(stringResource(it), style = MaterialTheme.typography.bodySmall) }
                    Text(stringResource(R.string.estado_ancla, estadoAncla), style = MaterialTheme.typography.labelSmall)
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
                Button(onClick = {
                    reconociendo = !reconociendo
                    if (!reconociendo) { cajas = emptyList(); estadistica = ""; control.fps = 0.0; control.tUltimo = 0L }
                }) { Text(stringResource(if (reconociendo) R.string.boton_detener else R.string.boton_iniciar)) }
                alAbrirPrueba?.let { Button(onClick = it) { Text(stringResource(R.string.boton_prueba_offline)) } }
                if (ancla != null) {
                    Button(onClick = {
                        ancla?.detach()
                        ancla = null
                        estadoAncla = "-"
                        aviso = R.string.panel_eliminado
                    }) { Text(stringResource(R.string.boton_eliminar)) }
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

/** Un color por clase (bolígrafo, laptop, libro, moneda, mouse). */
private val coloresClase = listOf(
    Color(0xFFE53935), Color(0xFF1E88E5), Color(0xFF43A047), Color(0xFFFDD835), Color(0xFF8E24AA),
)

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
