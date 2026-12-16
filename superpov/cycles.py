"""Representative cycles from the standard R = DV reduction on SuPerPoV's polar mesh.

For one day's height field this module runs the textbook persistence algorithm
(ordinary superlevel filtration, left-to-right Z/2 column reduction, no clearing)
and reads three kinds of representative for each H1 bar:

* ``rim``  - the R column of the bar's death triangle: the boundary of the whole
  basin at the bar's birth height. It equals the union-find loop of
  ``persistence.Diagram.cycle`` up to triangles that tie exactly at that height.
* ``V``    - the V column of the bar's birth edge (from reducing edges against
  vertices): the birth edge plus a path through higher ground. It depends on the
  reduction order and wraps extra area.
* ``core`` - not a cycle of the reduction: the part of the basin whose corners all
  lie in the deepest ``core_fraction`` of the bar, connected to its minimum.

Speed. Only the triangle-against-edge matrix is reduced (R only, V not tracked):
its R columns give the bars and the rim cycles. The V cycle of a birth edge is
read without reducing the edge-against-vertex matrix at all: in the standard
algorithm the edges that do not create a cycle are exactly Kruskal's spanning
forest in filtration order, and V of a birth edge is that edge plus the unique
path between its ends in that forest. So V comes from one minimum spanning tree.
This gives the same cycles as the full reduction (checked day by day) in well
under a second per day, with or without Numba.
"""
import numpy as np

try:
    from numba import njit
    from numba.typed import List as _List
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - plain Python fallback
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

    _List = list


@njit(cache=True)
def _symdiff(a, b):
    out = np.empty(len(a) + len(b), dtype=np.int64)
    i = j = k = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j]:
            out[k] = a[i]; i += 1; k += 1
        elif a[i] > b[j]:
            out[k] = b[j]; j += 1; k += 1
        else:
            i += 1; j += 1
    while i < len(a):
        out[k] = a[i]; i += 1; k += 1
    while j < len(b):
        out[k] = b[j]; j += 1; k += 1
    return out[:k]


@njit(cache=True)
def _reduce(cols, nrows):
    """Standard left-to-right reduction over Z/2, tracking V. Columns are sorted row ranks."""
    R = _List()
    V = _List()
    pivot = -np.ones(nrows, dtype=np.int64)
    for j in range(len(cols)):
        r = cols[j].copy()
        v = np.array([j], dtype=np.int64)
        while len(r) > 0 and pivot[r[-1]] >= 0:
            k = pivot[r[-1]]
            r = _symdiff(r, R[k])
            v = _symdiff(v, V[k])
        if len(r) > 0:
            pivot[r[-1]] = j
        R.append(r)
        V.append(v)
    return R, V


@njit(cache=True)
def _reduce_R(cols, nrows):
    """Standard left-to-right reduction over Z/2, R only."""
    R = _List()
    pivot = -np.ones(nrows, dtype=np.int64)
    for j in range(len(cols)):
        r = cols[j].copy()
        while len(r) > 0 and pivot[r[-1]] >= 0:
            r = _symdiff(r, R[pivot[r[-1]]])
        if len(r) > 0:
            pivot[r[-1]] = j
        R.append(r)
    return R


def _reduce_R_py(cols, nrows):
    """The same reduction in plain Python, with sets (fast enough without Numba)."""
    R = []
    pivot = {}
    for col in cols:
        r = set(col.tolist())
        while r:
            low = max(r)
            k = pivot.get(low)
            if k is None:
                pivot[low] = len(R)
                break
            r ^= R[k]
        R.append(r)
    return [np.array(sorted(r), dtype=np.int64) for r in R]


@njit(cache=True)
def _parity_fill(cyc, left, right, nt, ptr, adj):
    par = -np.ones(nt + 1, np.int64)
    par[nt] = 0
    stack = np.empty(nt + 1, np.int64)
    stack[0] = nt
    top = 1
    while top > 0:
        top -= 1
        u = stack[top]
        for q in range(ptr[u], ptr[u + 1]):
            e = adj[q]
            w = right[e] if left[e] == u else left[e]
            p = par[u] ^ (1 if cyc[e] else 0)
            if par[w] < 0:
                par[w] = p
                stack[top] = w
                top += 1
    return par[:nt]


class CycleEngine:
    """Prepared once per mesh (a ``persistence.PlanarSurface``); then call ``representatives``."""

    def __init__(self, surface, resolution=(46, 180), earth_radius_km=6371.0):
        self.surface = surface
        self.tri = np.asarray(surface.triangles)
        self.edges = np.asarray(surface.edges)
        nb = np.asarray(surface.neighbors)
        self.left, self.right = nb[:, 0].copy(), nb[:, 1].copy()
        self.nv, self.ne, self.nt = surface.vertex_count, len(self.edges), len(self.tri)
        key = {(a, b): i for i, (a, b) in enumerate(self.edges.tolist())}
        self.edge_key = key
        self.tri_edges = np.array([[key[tuple(sorted((t[0], t[1])))], key[tuple(sorted((t[1], t[2])))],
                                    key[tuple(sorted((t[0], t[2])))]] for t in self.tri.tolist()], np.int64)
        incident = [[] for _ in range(self.nt + 1)]
        for e, (a, b) in enumerate(nb.tolist()):
            incident[a].append(e)
            incident[b].append(e)
        self.ptr = np.r_[0, np.cumsum([len(x) for x in incident])].astype(np.int64)
        self.adj = np.array([e for x in incident for e in x], np.int64)
        self.interior = np.flatnonzero(self.right < self.nt)
        rows, cols = resolution
        idx = np.arange(self.nv)
        self.lat = 90.0 - (90.0 / (rows - 1)) * (idx // cols)
        self.lon = (360.0 / cols) * (idx % cols)
        # North-polar Lambert equal-area coordinates (km), for maps and areas.
        rho = 2 * earth_radius_km * np.sin(np.radians(90 - self.lat) / 2)
        self.x = rho * np.sin(np.radians(self.lon))
        self.y = -rho * np.cos(np.radians(self.lon))

    # -- the reduction ---------------------------------------------------------
    def _orders(self, values, tie, seed):
        nv, ne, nt = self.nv, self.ne, self.nt
        if tie == "index":
            kv, ke, kt = np.arange(nv), np.arange(ne), np.arange(nt)
        else:
            rng = np.random.default_rng(seed)
            kv, ke, kt = rng.permutation(nv), rng.permutation(ne), rng.permutation(nt)
        ov = np.lexsort((kv, -values))
        oe = np.lexsort((ke, -values[self.edges].min(1)))
        ot = np.lexsort((kt, -values[self.tri].min(1)))
        return ov, oe, ot

    def reduce(self, values, tie="index", seed=0, full=False):
        """Bars longest first, each with its birth edge, death triangle and R cycle.

        ``full=True`` runs the textbook reduction of both matrices with V tracked
        (slow; needs Numba to be practical) and is kept to check the fast path.
        """
        values = np.asarray(values, dtype=np.float64)
        ov, oe, ot = self._orders(values, tie, seed)
        rank_e = np.empty(self.ne, np.int64); rank_e[oe] = np.arange(self.ne)
        cols2 = [np.sort(rank_e[self.tri_edges[t]]) for t in ot]
        if full:
            rank_v = np.empty(self.nv, np.int64); rank_v[ov] = np.arange(self.nv)
            R1, V1 = _reduce(_List([np.sort(rank_v[self.edges[e]]) for e in oe]), self.nv)
            R2, _ = _reduce(_List(cols2), self.ne)
        elif HAVE_NUMBA:
            R2 = _reduce_R(_List(cols2), self.ne)
        else:
            R2 = _reduce_R_py(cols2, self.ne)
        bars = []
        for j in range(self.nt):
            r = R2[j]
            if len(r):
                s = int(r[-1])
                high = values[self.edges[oe[s]]].min()
                low = values[self.tri[ot[j]]].min()
                if high - low > 1e-5:
                    bar = dict(high=high, low=low, persistence=high - low, birth_edge=int(oe[s]),
                               death_triangle=int(ot[j]), R_edges=oe[np.asarray(r)])
                    if full:
                        bar["V_edges"] = oe[np.asarray(V1[s])]
                    bars.append(bar)
        bars.sort(key=lambda b: (-b["persistence"], -b["low"]))
        if not full:
            self._attach_V(bars, rank_e)
        return bars

    def _attach_V(self, bars, rank_e, k=None):
        """V cycle of each birth edge: the edge plus its path in Kruskal's spanning forest."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
        if not bars:
            return
        w = (rank_e + 1).astype(np.float64)  # distinct, positive: MST = Kruskal in filtration order
        g = coo_matrix((w, (self.edges[:, 0], self.edges[:, 1])), shape=(self.nv, self.nv)).tocsr()
        tree = minimum_spanning_tree(g)
        order, pred = breadth_first_order(tree, 0, directed=False, return_predecessors=True)
        depth = np.zeros(self.nv, np.int64)
        for v in order[1:]:
            depth[v] = depth[pred[v]] + 1
        for bar in bars:
            a, b = (int(x) for x in self.edges[bar["birth_edge"]])
            path = [bar["birth_edge"]]
            while a != b:
                if depth[a] >= depth[b]:
                    path.append(self.edge_key[(min(a, pred[a]), max(a, pred[a]))]); a = int(pred[a])
                else:
                    path.append(self.edge_key[(min(b, pred[b]), max(b, pred[b]))]); b = int(pred[b])
            bar["V_edges"] = np.array(path, dtype=np.int64)

    # -- regions and descriptors ----------------------------------------------
    def region_of_cycle(self, edge_ids):
        cyc = np.zeros(self.ne, bool)
        cyc[edge_ids] = True
        return np.flatnonzero(_parity_fill(cyc, self.left, self.right, self.nt, self.ptr, self.adj) == 1)

    def boundary_edges(self, triangles):
        inside = np.zeros(self.nt + 1, bool)
        inside[triangles] = True
        return np.flatnonzero(inside[self.left] != inside[self.right])

    def core_region(self, values, bar, fraction=0.25):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        level = bar["low"] + fraction * bar["persistence"]
        inside = np.zeros(self.nt, bool)
        inside[self.region_of_cycle(bar["R_edges"])] = True
        inside &= values[self.tri].max(1) <= level
        inside[bar["death_triangle"]] = True
        e = self.interior[inside[self.left[self.interior]] & inside[self.right[self.interior]]]
        graph = coo_matrix((np.ones(len(e)), (self.left[e], self.right[e])), shape=(self.nt, self.nt))
        _, label = connected_components(graph, directed=False)
        return np.flatnonzero(inside & (label == label[bar["death_triangle"]]))

    def representatives(self, values, k=3, tie="index", core_fraction=0.25):
        """The ``k`` longest bars with ``rim``, ``V`` and ``core`` edge lists (vertex pairs)."""
        out = []
        for bar in self.reduce(values, tie=tie)[:k]:
            core = self.core_region(values, bar, core_fraction)
            bar = dict(bar)
            bar["rim"] = self.edges[bar["R_edges"]]
            bar["V"] = self.edges[bar["V_edges"]]
            bar["core"] = self.edges[self.boundary_edges(core)]
            bar["minimum_vertex"] = int(self.tri[bar["death_triangle"]][np.argmin(values[self.tri[bar["death_triangle"]]])])
            out.append(bar)
        return out
