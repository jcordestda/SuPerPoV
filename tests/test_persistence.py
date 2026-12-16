"""SuPerPoV's homegrown persistence, checked bar for bar against GUDHI.

GUDHI is only needed for the comparisons; those tests skip without it.
"""
from collections import Counter
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import Delaunay

from superpov import persistence
from superpov.compute import DailyAnalyzer

HAS_GUDHI = importlib.util.find_spec('gudhi') is not None
HAS_NUMBA = importlib.util.find_spec('numba') is not None
SQUARE = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]  # Four triangles around vertex 4.


def meshes(resolution):
    """The application's two triangulations: polar disk and doubled grid."""
    rows, columns = resolution
    r, theta = np.meshgrid(np.linspace(.001, 4., rows),
                           np.linspace(0., 2 * np.pi, columns, endpoint=False), indexing='ij')
    polar = np.column_stack(((r * np.cos(theta)).ravel(), (r * np.sin(theta)).ravel()))
    x, y = np.meshgrid(np.linspace(0., 90., rows),
                      np.linspace(0., 720., 2 * columns, endpoint=False), indexing='ij')
    grid = np.column_stack((x.ravel(), y.ravel()))
    return [Delaunay(points).simplices for points in (polar, grid)]


def vortex_fields(resolution, rng, count):
    """Height fields shaped like the stratosphere: a polar low, waves, noise, rounding.

    Rounding to whole metres makes many exactly equal heights, so equal
    lifetimes (ties) appear often; that is where bar order matters.
    """
    rows, columns = resolution
    lat = np.linspace(90., 0., rows)[:, None]
    lon = np.linspace(0., 2 * np.pi, columns, endpoint=False)[None, :]
    for _ in range(count):
        depth = rng.uniform(200., 2500.)
        field = 31000. - depth * np.exp(-((90. - lat) / rng.uniform(15., 40.)) ** 2)
        field = field + rng.uniform(0., 900.) * np.exp(-((65. - lat) / 15.) ** 2) * np.cos(
            rng.integers(1, 4) * lon + rng.uniform(0., 2 * np.pi))
        field = field + rng.normal(0., rng.choice([.5, 5., 40.]), (rows, columns))
        yield np.round(field, rng.choice([0, 1, 4])).ravel()


def doubled(field, resolution):
    grid = field.reshape(resolution)
    return np.hstack((grid, grid)).ravel()


class SmallSurfaceTests(unittest.TestCase):
    def test_interior_minimum_is_one_loop(self):
        surface = persistence.PlanarSurface(SQUARE, 5)
        self.assertEqual(surface.pairs([8., 8., 8., 8., -3.]), [(8., -3.)])
        self.assertEqual(surface.pairs([8., 8., 8., 8., 9.]), [])
        self.assertEqual(surface.pairs([8.] * 5), [])

    def test_persistence_cutoff_is_strict(self):
        surface = persistence.PlanarSurface(SQUARE, 5)
        cutoff = 1e-5
        for high, expected in ((np.nextafter(cutoff, 0.), []), (cutoff, []),
                               (np.nextafter(cutoff, np.inf), [(np.nextafter(cutoff, np.inf), 0.)])):
            self.assertEqual(surface.pairs([high] * 4 + [0.]), expected)
        self.assertEqual(surface.pairs([2.] * 4 + [1.], min_persistence=1.), [])
        self.assertEqual(surface.pairs([2.] * 4 + [1.], min_persistence=0.), [(2., 1.)])

    def test_invalid_meshes_and_values_are_rejected(self):
        for triangles, count in (([[0, 1, 2], [0, 1, 3], [0, 1, 4]], 5),
                                 ([[0, 1, 2], [2, 0, 1]], 3),
                                 ([[0, 0, 1]], 2), ([[0, 1, -1]], 3),
                                 ([[0, 1, 3]], 3), ([[0., 1.5, 2.]], 3),
                                 ([[0, 1]], 3), ([], 3), ([[0, 1, 2]], 2.5)):
            with self.subTest(triangles=triangles, count=count), self.assertRaises(ValueError):
                persistence.PlanarSurface(triangles, count)
        surface = persistence.PlanarSurface([[0, 1, 2]], 3)
        for values in ([1., 2.], [1., 2., np.nan], [1., 2., np.inf], [[1., 2., 3.]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                surface.pairs(values)
        for cutoff in (-1., np.inf, np.nan):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                surface.pairs([1., 2., 3.], min_persistence=cutoff)

    def test_input_arrays_are_not_modified_or_shared(self):
        triangles = np.array(SQUARE)
        surface = persistence.PlanarSurface(triangles, 5)
        triangles[:] = 0
        values = np.array([9., 9., 9., 9., 2.])
        self.assertEqual(surface.pairs(values), [(9., 2.)])
        self.assertEqual(surface.pairs(values), [(9., 2.)])
        np.testing.assert_array_equal(values, [9., 9., 9., 9., 2.])

    def test_cycle_of_the_square_is_its_outer_boundary(self):
        diagram = persistence.PlanarSurface(SQUARE, 5).diagram([8., 8., 8., 8., -3.])
        np.testing.assert_array_equal(np.sort(diagram.region(0)), [0, 1, 2, 3])
        self.assertEqual(sorted(map(tuple, diagram.cycle(0).tolist())),
                         [(0, 1), (0, 3), (1, 2), (2, 3)])


class BackendTests(unittest.TestCase):
    def pairs_with(self, backend, surface, values):
        if backend == 'python':
            with patch.object(persistence, '_BACKEND', 'python'), \
                    patch.object(persistence, '_COMPILED', None):
                return surface.pairs(values)
        return surface.pairs(values)

    @unittest.skipUnless(HAS_NUMBA, 'Numba is not installed')
    def test_numba_and_plain_python_give_identical_bars(self):
        if persistence.backend() != 'numba':
            self.skipTest('Numba is switched off with SUPERPOV_NO_NUMBA')
        resolution = (12, 30)
        surfaces = [persistence.PlanarSurface(t, np.prod(resolution) * k)
                    for t, k in zip(meshes(resolution), (1, 2))]
        for field in vortex_fields(resolution, np.random.default_rng(5), 10):
            for surface, values in zip(surfaces, (field, doubled(field, resolution))):
                self.assertEqual(self.pairs_with('python', surface, values),
                                 self.pairs_with('numba', surface, values))


@unittest.skipUnless(HAS_GUDHI, 'GUDHI is only needed for the reference comparison')
class MatchesGudhiTests(unittest.TestCase):
    """Every bar, in GUDHI's order, as exact float64 values."""

    def compare(self, resolution, fields):
        reference = DailyAnalyzer(resolution, method='direct')
        reference._prepare_geometry()
        surfaces = [persistence.PlanarSurface(t, np.prod(resolution) * k)
                    for t, k in zip(reference._triangles, (1, 2))]
        for number, field in enumerate(fields):
            for mesh, values in enumerate((field, doubled(field, resolution))):
                with self.subTest(resolution=resolution, field=number, mesh=mesh):
                    expected = reference._pairs(reference._templates[mesh], values)
                    self.assertEqual(surfaces[mesh].pairs(values), expected)

    def test_small_meshes_with_ties_negative_and_tiny_values(self):
        for resolution in ((2, 3), (4, 8), (9, 17)):
            rng = np.random.default_rng(317)
            size = np.prod(resolution)
            fields = [rng.normal(-32., 15., size) for _ in range(5)]
            fields += [rng.integers(-3, 4, size).astype(float) for _ in range(20)]
            fields += [np.full(size, -17.), rng.normal(0., 1e-5, size)]
            self.compare(resolution, fields)

    def test_vortex_like_fields_at_the_application_resolution(self):
        resolution = (46, 180)
        self.compare(resolution, list(vortex_fields(resolution, np.random.default_rng(11), 6)))

    def test_many_ties_in_the_longest_lifetime_choose_gudhis_bar(self):
        resolution = (6, 10)
        rng = np.random.default_rng(23)
        fields, tied = [], 0
        while tied < 25:
            field = rng.integers(0, 4, np.prod(resolution)).astype(float)
            bars = persistence.PlanarSurface(meshes(resolution)[0], np.prod(resolution)).pairs(field)
            if len(bars) > 1 and bars[0][0] - bars[0][1] == bars[1][0] - bars[1][1] \
                    and bars[0][1] != bars[1][1]:
                fields.append(field)
                tied += 1
        self.compare(resolution, fields)


class RepresentativeCycleTests(unittest.TestCase):
    def test_cycles_are_closed_loops_above_the_bar_height(self):
        resolution = (20, 40)
        triangles = meshes(resolution)[0]
        surface = persistence.PlanarSurface(triangles, np.prod(resolution))
        boundary = set(map(tuple, surface.edges[surface.neighbors[:, 1] == surface.face_count].tolist()))
        for field in vortex_fields(resolution, np.random.default_rng(2), 4):
            diagram = surface.diagram(field)
            for k in range(min(len(diagram), 5)):
                with self.subTest(bar=k):
                    high, low = diagram.pairs[k]
                    region = diagram.region(k)
                    # The basin holds the minimum that gave the loop its low.
                    self.assertAlmostEqual(field[triangles[region]].min(), low)
                    edges = diagram.cycle(k)
                    self.assertTrue(len(edges))
                    self.assertTrue((field[edges] >= high).all())
                    # Inside the disk every vertex of the loop has even degree.
                    inner = [edge for edge in map(tuple, edges.tolist()) if edge not in boundary]
                    if len(inner) == len(edges):
                        degree = Counter(np.ravel(inner).tolist())
                        self.assertTrue(all(d % 2 == 0 for d in degree.values()))


if __name__ == '__main__':
    unittest.main()
