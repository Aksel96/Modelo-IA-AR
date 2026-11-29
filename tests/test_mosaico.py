"""Tests del mosaico 2x2 (experimento E7, bandera MOSAICO_P).  Uso, desde la raíz del repo:

    python -B -m unittest tests.test_mosaico -v

No entrenan (train.py no se importa ni se ejecuta) ni modifican archivos del proyecto.
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

import config as C
import data as D
from model import construir_ssd

RAIZ = Path(__file__).resolve().parents[1]
S, M = C.IMG_SIZE, C.MAX_CAJAS


def _gt(filas):
    g = np.full((M, 5), -1.0, np.float32)
    g[: len(filas)] = filas
    return tf.constant(g)


def _con_p(p, fn):
    prev = C.MOSAICO_P
    C.MOSAICO_P = p
    try:
        return fn()
    finally:
        C.MOSAICO_P = prev


class TestGeometria(unittest.TestCase):
    def setUp(self):
        # 4 imágenes de color uniforme distinto para identificar cada cuadrante.
        colores = [0.1, 0.4, 0.7, 0.9]
        self.imgs = [tf.fill((S, S, 3), c) for c in colores]
        self.gts = [_gt([[0, 0.5, 0.5, 0.2, 0.4]]), _gt([[1, 0.2, 0.3, 0.1, 0.1]]),
                    _gt([[3, 0.8, 0.6, 0.3, 0.2], [3, 0.1, 0.1, 0.05, 0.05]]), _gt([[4, 0.5, 0.9, 0.4, 0.2]])]

    def _mos(self, p):
        return _con_p(p, lambda: D._mosaico((self.imgs[0], self.gts[0]),
                                            (tf.stack(self.imgs[1:]), tf.stack(self.gts[1:]))))

    def test_p0_devuelve_la_muestra_sin_cambios(self):
        img, gt = self._mos(0.0)
        self.assertTrue(np.array_equal(img.numpy(), self.imgs[0].numpy()))
        self.assertTrue(np.array_equal(gt.numpy(), self.gts[0].numpy()))

    def test_p1_cuadrantes_y_formas(self):
        img, gt = self._mos(1.0)
        self.assertEqual(img.shape, (S, S, 3)); self.assertEqual(gt.shape, (M, 5))
        h = S // 2
        for (y, x), c in zip([(0, 0), (0, h), (h, 0), (h, h)], [0.1, 0.4, 0.7, 0.9]):
            self.assertTrue(np.allclose(img.numpy()[y:y + h, x:x + h], c), (y, x, c))

    def test_p1_cajas_reescaladas_y_desplazadas(self):
        _, gt = self._mos(1.0)
        g = gt.numpy()
        validas = g[g[:, 0] >= 0]
        esperadas = np.array([
            [0, 0.25, 0.25, 0.10, 0.20],            # cuadrante 0: c*0.5, tam*0.5
            [1, 0.60, 0.15, 0.05, 0.05],            # cuadrante 1: x + 0.5
            [3, 0.40, 0.80, 0.15, 0.10],            # cuadrante 2: y + 0.5
            [3, 0.05, 0.55, 0.025, 0.025],
            [4, 0.75, 0.95, 0.20, 0.10],            # cuadrante 3: x + 0.5, y + 0.5
        ], np.float32)
        self.assertEqual(len(validas), 5)
        self.assertTrue(np.allclose(validas, esperadas, atol=1e-6), validas)
        self.assertTrue(np.all(g[5:] == -1.0))      # relleno intacto

    def test_demasiadas_cajas_no_hace_mosaico(self):
        llenas = [_gt([[2, 0.5, 0.5, 0.1, 0.1]] * 6) for _ in range(4)]     # 24 > MAX_CAJAS
        img, gt = _con_p(1.0, lambda: D._mosaico((self.imgs[0], llenas[0]),
                                                 (tf.stack(self.imgs[1:]), tf.stack(llenas[1:]))))
        self.assertTrue(np.array_equal(img.numpy(), self.imgs[0].numpy()))
        self.assertTrue(np.array_equal(gt.numpy(), llenas[0].numpy()))

    def test_justo_max_cajas_si_hace_mosaico_y_las_conserva_todas(self):
        cinco = [_gt([[2, 0.5, 0.5, 0.1, 0.1]] * 5) for _ in range(4)]      # 20 == MAX_CAJAS
        _, gt = _con_p(1.0, lambda: D._mosaico((self.imgs[0], cinco[0]),
                                               (tf.stack(self.imgs[1:]), tf.stack(cinco[1:]))))
        self.assertEqual(int((gt.numpy()[:, 0] >= 0).sum()), 20)


class TestConfigEntorno(unittest.TestCase):
    @staticmethod
    def _leer(valor):
        env = {k: v for k, v in os.environ.items() if k != "MOSAICO_P"}
        if valor is not None:
            env["MOSAICO_P"] = valor
        return subprocess.run([sys.executable, "-B", "-c", "import config as C; print(repr(C.MOSAICO_P))"],
                              cwd=RAIZ, env=env, capture_output=True, text=True)

    def test_sin_variable_es_cero(self):
        for v in (None, "", " "):
            r = self._leer(v)
            self.assertEqual((r.returncode, r.stdout.strip()), (0, "0.0"), r.stderr[-300:])

    def test_valores(self):
        self.assertEqual(self._leer("0.5").stdout.strip(), "0.5")
        for v in ("1.5", "-0.1"):
            self.assertNotEqual(self._leer(v).returncode, 0, v)


class TestIntegracion(unittest.TestCase):
    def test_dataset_de_entrenamiento_con_mosaico(self):
        """Con datos reales: un lote con MOSAICO_P=1 tiene la forma esperada y objetivos válidos."""
        def lote():
            return next(iter(D.construir_dataset("train", entrenamiento=True)))
        x, y = _con_p(1.0, lote)
        self.assertEqual(tuple(x.shape), (C.BATCH_SIZE, S, S, 3))
        self.assertEqual(tuple(y.shape)[1:], (2046, 5))
        self.assertGreater(int(tf.reduce_sum(tf.cast(y[..., 0] > 0, tf.int32))), 0)

    def test_validacion_no_cambia(self):
        a = _con_p(0.0, lambda: next(iter(D.construir_dataset("val", entrenamiento=False))))
        b = _con_p(1.0, lambda: next(iter(D.construir_dataset("val", entrenamiento=False))))
        self.assertTrue(np.array_equal(a[0].numpy(), b[0].numpy()))
        self.assertTrue(np.array_equal(a[1].numpy(), b[1].numpy()))

    def test_misma_semilla_mismos_pesos_iniciales_con_y_sin_mosaico(self):
        """Condición de comparabilidad con el Run 6: el dataset con mosaico no altera los pesos iniciales."""
        def pesos(p):
            def f():
                tf.keras.utils.set_random_seed(42)
                D.construir_dataset("train", entrenamiento=True)
                D.construir_dataset("val", entrenamiento=False)
                return construir_ssd().get_weights()
            return _con_p(p, f)
        a, b = pesos(0.0), pesos(0.5)
        self.assertTrue(all(np.array_equal(x, z) for x, z in zip(a, b)))


if __name__ == "__main__":
    unittest.main()
