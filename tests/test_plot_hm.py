import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pyhough import hm


class TestPlotHoughMap(unittest.TestCase):
    def setUp(self):
        self.fs = np.array([145.0, 145.1, 145.2])
        self.sds = np.array([-1e-9, 0.0])
        self.counts = np.arange(6).reshape(2, 3)

    def tearDown(self):
        plt.close("all")

    def test_standalone_existing_call(self):
        mesh = hm.plot_hm(self.fs, self.sds, self.counts, 145.1)
        fig = mesh.axes.figure
        self.assertEqual(len(fig.axes), 2)
        np.testing.assert_allclose(mesh.axes.get_xlim(), [145.05, 145.15])
        self.assertEqual(mesh.get_clim(), (0, 5))

    def test_two_maps_one_shared_colorbar(self):
        fig, axes = plt.subplots(1, 2, layout="constrained")
        # The supplied axes must be used even when another figure is current.
        other = plt.figure()
        meshes = [
            hm.plot_hm(self.fs, self.sds, values, ax=ax,
                       vmin=0, vmax=10, colorbar=False)
            for ax, values in zip(axes, [self.counts, 2*self.counts])
        ]
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(len(other.axes), 0)
        for ax, mesh in zip(axes, meshes):
            self.assertIs(mesh.axes, ax)
            self.assertEqual(mesh.get_clim(), (0, 10))
        fig.colorbar(meshes[0], ax=axes, label="Number count")
        fig.canvas.draw()
        self.assertEqual(len(fig.axes), 3)

    def test_external_axis_with_own_colorbar(self):
        fig, ax = plt.subplots()
        mesh = hm.plot_hm(self.fs, self.sds, self.counts, ax=ax, cmap="viridis")
        self.assertIs(mesh.axes, ax)
        self.assertEqual(mesh.get_cmap().name, "viridis")
        self.assertEqual(len(fig.axes), 2)
