"""Vineyards: H1 bars followed continuously from one day to the next.

Between two consecutive days the height field is interpolated linearly in steps
that change no grid value by more than ``step_m`` metres, and the diagram is
computed at every step with the homegrown engine. A bar keeps its vine while its
simplex pair (rim edge, basin root triangle) is unchanged. When the pair changes
(a transposition), it is matched to the previous step's bar within twice the
step's largest height change, the bound the stability theorem guarantees. Bars
left unmatched start or end at the diagonal. A violation of that bound is
counted, not hidden.

Vines follow the diagram, not the map: when two basins swap which one is deeper,
each bar's minimum moves to the other low. ``Vineyard.minimum`` gives where each
vine's minimum sits at each daily snapshot, so those trades can be seen.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Vineyard:
    t: np.ndarray            # time in days from the first field (fractional inside a day)
    vine: np.ndarray         # vine id of each recorded point
    high: np.ndarray
    low: np.ndarray
    root: np.ndarray         # basin root triangle (the bar's death simplex)
    violations: list = field(default_factory=list)
    ambiguous: int = 0

    @property
    def persistence(self):
        return self.high - self.low

    def daily(self, day):
        """Points recorded at the snapshot of ``day`` (an integer index)."""
        mask = np.isclose(self.t, day)
        return {k: getattr(self, k)[mask] for k in ("vine", "high", "low", "root")}

    def lifetimes(self):
        out = {}
        for v in np.unique(self.vine):
            m = self.vine == v
            out[int(v)] = (self.t[m].min(), self.t[m].max(), self.persistence[m].max())
        return out


def _bars(surface, values):
    dg = surface.diagram(values)
    return [(int(e), int(r), h, l) for e, r, (h, l) in zip(dg.edge_index, dg._root, dg.pairs)]


def compute_vineyard(surface, fields, step_m=2.0, keep_min=1.0, progress=None):
    """Vineyard over consecutive daily ``fields`` (array days x vertices).

    Every bar is tracked; points are recorded when a bar is longer than ``keep_min``
    metres, and always at the daily snapshots.
    """
    from scipy.optimize import linear_sum_assignment
    fields = np.asarray(fields, dtype=np.float64)
    rec_t, rec_v, rec_h, rec_l, rec_r = [], [], [], [], []
    violations, ambiguous = [], 0
    next_id = 0
    prev = []
    for e, r, h, l in _bars(surface, fields[0]):
        prev.append([e, r, h, l, next_id]); next_id += 1
    for e, r, h, l, v in prev:
        rec_t.append(0.0); rec_v.append(v); rec_h.append(h); rec_l.append(l); rec_r.append(r)
    for d in range(len(fields) - 1):
        a, b = fields[d], fields[d + 1]
        span = np.abs(b - a).max()
        n = max(1, int(np.ceil(span / step_m)))
        eps = span / n
        for i in range(1, n + 1):
            s = i / n
            cur = _bars(surface, (1 - s) * a + s * b)
            new = [None] * len(cur)
            by_pair = {(p[0], p[1]): p for p in prev}
            used = set()
            for j, (e, r, h, l) in enumerate(cur):
                p = by_pair.get((e, r))
                if p is not None:
                    new[j] = p[4]; used.add(p[4])
            rest_prev = [p for p in prev if p[4] not in used]
            rest_cur = [j for j in range(len(cur)) if new[j] is None]
            if rest_prev and rest_cur:
                dist = np.array([[max(abs(p[2] - cur[j][2]), abs(p[3] - cur[j][3])) for j in rest_cur]
                                 for p in rest_prev])
                rows, cols = linear_sum_assignment(dist)
                for x, y in zip(rows, cols):
                    if dist[x, y] <= 2 * eps + 1e-9:
                        new[rest_cur[y]] = rest_prev[x][4]; used.add(rest_prev[x][4])
                        if (dist[:, y] <= 2 * eps + 1e-9).sum() > 1:
                            ambiguous += 1
            for p in prev:
                if p[4] not in used and p[2] - p[3] > 2 * eps + 1e-9:
                    violations.append((d + s, p[4], p[2] - p[3], eps))
            for j in range(len(cur)):
                if new[j] is None:
                    if cur[j][2] - cur[j][3] > 2 * eps + 1e-9:
                        violations.append((d + s, None, cur[j][2] - cur[j][3], eps))
                    new[j] = next_id; next_id += 1
            prev = [[cur[j][0], cur[j][1], cur[j][2], cur[j][3], new[j]] for j in range(len(cur))]
            for e, r, h, l, v in prev:
                if h - l > keep_min or i == n:
                    rec_t.append(d + s); rec_v.append(v); rec_h.append(h); rec_l.append(l); rec_r.append(r)
        if progress is not None:
            progress(d + 1, len(fields) - 1)
    return Vineyard(np.array(rec_t), np.array(rec_v), np.array(rec_h), np.array(rec_l),
                    np.array(rec_r), violations, ambiguous)


def rank_swaps(vineyard, vine_a, vine_b):
    """Times at which two vines exchange order by bar length."""
    times = {}
    for v in (vine_a, vine_b):
        m = vineyard.vine == v
        times[v] = dict(zip(np.round(vineyard.t[m], 9), vineyard.persistence[m]))
    common = sorted(set(times[vine_a]) & set(times[vine_b]))
    diff = np.sign([times[vine_a][t] - times[vine_b][t] for t in common])
    return [common[k + 1] for k in np.flatnonzero(np.diff(diff) != 0)]
