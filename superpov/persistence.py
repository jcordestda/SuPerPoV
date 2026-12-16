"""Homegrown persistent homology for SuPerPoV's triangulated planar surfaces.

This module replaces GUDHI in the application. It is written for one job: the
loops (first homology, H1) that the polar vortex makes in a height field drawn
on a flat triangulated disk or strip. Nothing here needs a compiler.

How it works
------------
The published method takes the superlevel sets of the height field (or,
equivalently, the sublevel sets of the negated heights, which is what GUDHI's
"direct" mode computes). A loop is born when the heights around a low-height
basin close up at height ``high``, and it dies when the basin fills at height
``low``, the basin's minimum. Each loop is reported as ``(high, low)`` and its
lifetime ``high - low`` is the depth used in the scores.

For a surface that lies flat in the plane, Alexander duality turns those loops
into something much simpler: basins of triangles that merge as the height rises.

* Every triangle is a node, "born" at the lowest of its three corner heights.
* Every triangle edge links its two triangles at the lower of its two endpoint
  heights. Edges on the outer boundary link to one extra node, the outside,
  which is older than everything.
* Walking the edges from lowest to highest link height and merging the nodes
  with union-find, each merge of two basins kills the younger one (the one with
  the higher minimum). That merge is one loop: ``high`` is the link height and
  ``low`` the younger basin's minimum.

That is the "elder rule" for connected components, which takes only a sort and a
nearly linear scan, instead of the matrix reduction a general library performs.
The same idea is in Obayashi, *Stable volumes for persistent homology*, 2023,
section 2.4 and Theorem E.

Representative cycles
---------------------
The younger basin just before it merges is a set of triangles; its boundary is a
loop of primal edges around the vortex at height ``high``. ``Diagram`` keeps the
merge order, so ``Diagram.region`` and ``Diagram.cycle`` can return that set of
triangles and that loop for any bar when a plot needs them.

Speed
-----
The scan is one loop. If the optional package Numba is installed, the loop is
compiled once (cached on disk in ``__pycache__``) and runs at compiled speed. Without
Numba the same loop runs as plain Python, which is still quicker than GUDHI for
these surfaces. ``backend()`` says which one is in use.
"""
import operator
import os

import numpy as np


def _scan(face_birth, edge_order, left, right, weight, min_persistence,
          parent, out_high, out_low, out_edge, out_root):
    """Merge basins along the sorted edges and record each loop that dies.

    The arguments are either NumPy arrays (Numba) or Python lists (plain Python):
    the code is the same for both. ``parent`` must start as ``0, 1, ..., n``.
    Returns the number of loops written to the four ``out_*`` sequences.
    """
    count = 0
    for edge in edge_order:
        # Find both roots with path halving.
        a = left[edge]
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        b = right[edge]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a == b:
            continue
        # Elder rule: the basin with the lower minimum survives; equal minima
        # keep the lower index (the outside node has the highest index but is
        # born at minus infinity, so it always survives).
        if face_birth[a] > face_birth[b] or (face_birth[a] == face_birth[b] and a > b):
            a, b = b, a
        high = weight[edge]
        low = face_birth[b]
        if high - low > min_persistence:
            out_high[count] = high
            out_low[count] = low
            out_edge[count] = edge
            out_root[count] = b
            count += 1
        parent[b] = a
    return count


_COMPILED = None
_BACKEND = None


def backend():
    """Return ``'numba'`` or ``'python'``, the engine that runs the scan."""
    _kernel()
    return _BACKEND


def _kernel():
    """Pick the scan once: Numba when importable and not disabled, else Python."""
    global _COMPILED, _BACKEND
    if _BACKEND is None:
        if os.environ.get('SUPERPOV_NO_NUMBA'):
            _BACKEND = 'python'
        else:
            try:
                import numba
            except ImportError:
                _BACKEND = 'python'
            else:
                _COMPILED = numba.njit(cache=True, nogil=True)(_scan)
                _BACKEND = 'numba'
    return _COMPILED


class Diagram:
    """The loops of one height field, longest first, in GUDHI's order.

    ``pairs`` is a list of ``(high, low)`` tuples. Bars with equal lifetimes are
    ordered by higher ``low`` first, the order in which GUDHI's cohomology
    algorithm records them, so the first bar matches GUDHI's on tied days too.
    ``edges[k]`` is the primal edge whose height ``high`` closed loop ``k``, and
    ``regions``/``cycles`` give its basin and boundary on request.
    """

    def __init__(self, surface, values, high, low, edge, root):
        order = np.lexsort((-low, -(high - low)))
        self.surface = surface
        self.values = values
        self.high = high[order]
        self.low = low[order]
        self.edge_index = edge[order]
        self._root = root[order]
        self.pairs = list(zip(self.high.tolist(), self.low.tolist()))

    def __len__(self):
        return len(self.pairs)

    @property
    def edges(self):
        """Vertex pairs of the edges at which each loop closed."""
        return self.surface.edges[self.edge_index]

    def region(self, k):
        """Indices of the triangles in loop ``k``'s basin just before it fills.

        The scan is replayed in plain Python up to the merge that ended the loop,
        so this costs about as much as one diagram without Numba.
        """
        surface = self.surface
        birth, order, left, right, _ = surface._prepare(self.values)
        parent = list(range(len(birth)))
        stop = int(self.edge_index[k])

        def find(node):
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        for edge in order.tolist():
            if edge == stop:
                break
            a, b = find(left[edge]), find(right[edge])
            if a == b:
                continue
            if birth[a] > birth[b] or (birth[a] == birth[b] and a > b):
                a, b = b, a
            parent[b] = a
        root = find(int(self._root[k]))
        members = [face for face in range(surface.face_count) if find(face) == root]
        return np.array(members, dtype=np.int64)

    def cycle(self, k, fill_holes=True):
        """Primal edges, as vertex pairs, on the boundary of loop ``k``'s basin.

        This is a representative cycle for the loop: it runs around the vortex
        through vertices at or above ``high``. With ``fill_holes`` (the default)
        small islands of higher ground inside the basin are filled in first, so
        only the outer loop is returned; with ``fill_holes=False`` their small
        loops are included too. Edges on the outer boundary of the triangulation
        are included when the basin reaches it.
        """
        surface = self.surface
        left, right = surface.neighbors[:, 0], surface.neighbors[:, 1]
        inside = np.zeros(surface.face_count + 1, dtype=bool)
        inside[self.region(k)] = True
        if fill_holes:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            open_edge = ~inside[left] & ~inside[right]
            size = surface.face_count + 1
            graph = coo_matrix((np.ones(open_edge.sum()), (left[open_edge], right[open_edge])),
                               shape=(size, size))
            _, label = connected_components(graph, directed=False)
            inside |= label != label[surface.face_count]
        boundary = inside[left] != inside[right]
        return surface.edges[boundary]


class PlanarSurface:
    """A triangulated planar disk or strip, prepared once and reused every day.

    ``triangles`` are the original Delaunay triangles (vertex indices). The
    surface must be flat, have no interior holes and no edge shared by more than
    two triangles; the two SuPerPoV meshes (polar disk and doubled grid) are.
    """

    def __init__(self, triangles, vertex_count):
        try:
            vertex_count = operator.index(vertex_count)
        except TypeError as error:
            raise ValueError('vertex_count must be a positive integer') from error
        if vertex_count < 3:
            raise ValueError('vertex_count must be at least three')
        triangles = np.asarray(triangles)
        if (triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0
                or not np.issubdtype(triangles.dtype, np.integer)):
            raise ValueError('triangles must be a nonempty integer array with shape (n, 3)')
        if np.any(triangles < 0) or np.any(triangles >= vertex_count):
            raise ValueError('triangle vertex indices must lie within vertex_count')
        triangles = np.array(triangles, dtype=np.int64, order='C', copy=True)
        canonical = np.sort(triangles, axis=1)
        if np.any(canonical[:, 1:] == canonical[:, :-1]):
            raise ValueError('triangles must have three distinct vertices')
        if len(np.unique(canonical, axis=0)) != len(triangles):
            raise ValueError('duplicate triangles are not allowed')

        # Collect each primal edge once, with the one or two triangles beside it.
        edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
        edges.sort(axis=1)
        faces = np.tile(np.arange(len(triangles), dtype=np.int64), 3)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        edges, faces = edges[order], faces[order]
        starts = np.r_[0, np.flatnonzero(np.any(edges[1:] != edges[:-1], axis=1)) + 1]
        counts = np.diff(np.r_[starts, len(edges)])
        if np.any(counts > 2):
            raise ValueError('nonmanifold edge has more than two incident triangles')
        neighbors = np.empty((len(starts), 2), dtype=np.int64)
        neighbors[:, 0] = faces[starts]
        neighbors[:, 1] = len(triangles)  # The single outside node.
        interior = counts == 2
        neighbors[interior, 1] = faces[starts[interior] + 1]

        self.vertex_count = vertex_count
        self.face_count = len(triangles)
        self.triangles = triangles
        self.edges = np.ascontiguousarray(edges[starts])
        self.neighbors = neighbors
        for array in (self.triangles, self.edges, self.neighbors):
            array.setflags(write=False)
        self._left = np.ascontiguousarray(neighbors[:, 0])
        self._right = np.ascontiguousarray(neighbors[:, 1])
        self._left_list = self._left.tolist()
        self._right_list = self._right.tolist()

    def _check(self, values):
        values = np.ascontiguousarray(values, dtype=np.float64)
        if values.shape != (self.vertex_count,) or not np.isfinite(values).all():
            raise ValueError('values must be a finite one-dimensional array matching vertex_count')
        return values

    def _prepare(self, values):
        """Triangle births, sorted edge order and edge link heights for one day."""
        birth = np.empty(self.face_count + 1)
        birth[:-1] = values[self.triangles].min(axis=1)
        birth[-1] = -np.inf
        weight = values[self.edges].min(axis=1)
        order = np.argsort(weight, kind='stable')
        return birth, order, self._left_list, self._right_list, weight

    def diagram(self, values, min_persistence=1e-5):
        """Return the ``Diagram`` of loops longer than ``min_persistence``."""
        values = self._check(values)
        minimum = float(min_persistence)
        if not np.isfinite(minimum) or minimum < 0.:
            raise ValueError('min_persistence must be finite and nonnegative')
        birth, order, _, _, weight = self._prepare(values)
        size = self.face_count
        kernel = _kernel()
        if kernel is not None:
            parent = np.arange(size + 1, dtype=np.int64)
            high, low = np.empty(size), np.empty(size)
            edge, root = np.empty(size, dtype=np.int64), np.empty(size, dtype=np.int64)
            count = kernel(birth, order, self._left, self._right, weight, minimum,
                           parent, high, low, edge, root)
            high, low, edge, root = high[:count], low[:count], edge[:count], root[:count]
        else:
            high, low, edge, root = [0.] * size, [0.] * size, [0] * size, [0] * size
            count = _scan(birth.tolist(), order.tolist(), self._left_list, self._right_list,
                          weight.tolist(), minimum, list(range(size + 1)), high, low, edge, root)
            high, low = np.array(high[:count]), np.array(low[:count])
            edge, root = np.array(edge[:count], dtype=np.int64), np.array(root[:count], dtype=np.int64)
        return Diagram(self, values, high, low, edge, root)

    def pairs(self, values, min_persistence=1e-5):
        """Return ``(high, low)`` loops, longest first, as ``DailyAnalyzer`` expects."""
        return self.diagram(values, min_persistence).pairs
