"""Registration from star catalogues only (R4 in the technical report).

Every frame is fitted directly to the session anchor (no chained error):
  * predicted pairs: the field rotation/drift is extrapolated from the two
    previous fits of the chronological walk (DATE-OBS), then nearest
    neighbours are searched;
  * deterministic 2-point RANSAC (at most 512 hypotheses) + 3 refinement
    passes with the closed-form weighted SVD (Umeyama) rigid fit;
  * fallback: triangle-invariant matching in the spirit of Groth (1986);
  * accepted with at least 10 unique pairs within 1.5 px.
Photometry a_i = median(F_ref / F_i) over the matched stars.
"""

from __future__ import annotations

import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Rigid:
    theta: float
    tx: float
    ty: float

    def matrix(self) -> np.ndarray:
        c, s = math.cos(self.theta), math.sin(self.theta)
        return np.array([[c, -s], [s, c]])

    def apply(self, pts: np.ndarray) -> np.ndarray:
        return pts @ self.matrix().T + np.array([self.tx, self.ty])

    def inverse_params(self) -> Tuple[float, float, float, float, float, float]:
        """M, c such that p = M q + c (output -> source)."""
        r = self.matrix()
        m = r.T
        c = -m @ np.array([self.tx, self.ty])
        return m[0, 0], m[0, 1], m[1, 0], m[1, 1], c[0], c[1]


@dataclass
class RegResult:
    ok: bool
    transform: Optional[Rigid] = None
    pairs: int = 0
    rms: float = float("nan")
    a: float = 1.0
    method: str = ""
    reason: str = ""


def kabsch(p: np.ndarray, q: np.ndarray, w: Optional[np.ndarray] = None) -> Rigid:
    """Weighted least-squares rotation + translation, q ~ R p + t (Umeyama 1991)."""
    if w is None:
        w = np.ones(len(p))
    w = w / w.sum()
    pm = (w[:, None] * p).sum(0)
    qm = (w[:, None] * q).sum(0)
    c = ((p - pm) * w[:, None]).T @ (q - qm)
    u, _, vt = np.linalg.svd(c)
    v = vt.T
    d = np.sign(np.linalg.det(v @ u.T)) or 1.0
    r = v @ np.diag([1.0, d]) @ u.T
    t = qm - r @ pm
    return Rigid(math.atan2(r[1, 0], r[0, 0]), float(t[0]), float(t[1]))


def _unique_nearest(pred: np.ndarray, tree: cKDTree, tol: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dist, idx = tree.query(pred, k=1, distance_upper_bound=tol)
    ok = np.isfinite(dist)
    src = np.nonzero(ok)[0]
    dst = idx[ok]
    dd = dist[ok]
    if len(src) == 0:
        return src, dst, dd
    # one-to-one: keep the closest source for every anchor star
    order = np.argsort(dd, kind="stable")
    seen = set()
    keep = []
    for k in order:
        if dst[k] not in seen:
            seen.add(dst[k])
            keep.append(k)
    keep = np.array(sorted(keep), dtype=int)
    return src[keep], dst[keep], dd[keep]


class Registrar:
    def __init__(self, anchor_stars: np.ndarray, cfg):
        self.cfg = cfg
        self.ref = anchor_stars[:, :2].copy()
        self.ref_flux = anchor_stars[:, 2].copy()
        self.tree = cKDTree(self.ref)

    # -- core steps ------------------------------------------------------
    def _refine(self, stars: np.ndarray, t: Rigid) -> Tuple[Optional[Rigid], np.ndarray, np.ndarray, float]:
        p = stars[:, :2]
        tol = self.cfg.match_tolerance
        src = dst = np.zeros(0, dtype=int)
        rms = float("nan")
        for it in range(self.cfg.refine_passes):
            this_tol = tol * (2.0 if it == 0 else 1.0)
            src, dst, _ = _unique_nearest(t.apply(p), self.tree, this_tol)
            if len(src) < 3:
                return None, src, dst, rms
            w = np.sqrt(np.maximum(np.minimum(stars[src, 2], self.ref_flux[dst]), 1e-12))
            t = kabsch(p[src], self.ref[dst], w)
        src, dst, dd = _unique_nearest(t.apply(p), self.tree, tol)
        if len(dd):
            rms = float(np.sqrt(np.mean(dd ** 2)))
        return t, src, dst, rms

    def _ransac(self, stars: np.ndarray, cand_src: np.ndarray, cand_dst: np.ndarray) -> Optional[Rigid]:
        """Deterministic 2-point RANSAC over candidate correspondences."""
        if len(cand_src) < 2:
            return None
        p = stars[:, :2]
        # brightest candidates first (stars are sorted by flux in the catalogue)
        order = np.lexsort((cand_dst, cand_src))
        cand_src, cand_dst = cand_src[order], cand_dst[order]
        k = len(cand_src)
        limit = self.cfg.ransac_hypotheses
        best, best_score = None, -1
        tol = self.cfg.match_tolerance
        tested = 0
        for i, j in itertools.combinations(range(k), 2):
            if tested >= limit:
                break
            a, b = cand_src[i], cand_src[j]
            if a == b or cand_dst[i] == cand_dst[j]:
                continue
            vp = p[b] - p[a]
            vq = self.ref[cand_dst[j]] - self.ref[cand_dst[i]]
            lp, lq = np.hypot(*vp), np.hypot(*vq)
            if lp < 20.0 or abs(lp - lq) > 2.0 * tol + 0.002 * lp:
                continue
            tested += 1
            theta = math.atan2(vq[1], vq[0]) - math.atan2(vp[1], vp[0])
            c, s = math.cos(theta), math.sin(theta)
            mid_p = 0.5 * (p[a] + p[b])
            mid_q = 0.5 * (self.ref[cand_dst[i]] + self.ref[cand_dst[j]])
            tx = mid_q[0] - (c * mid_p[0] - s * mid_p[1])
            ty = mid_q[1] - (s * mid_p[0] + c * mid_p[1])
            hyp = Rigid(theta, tx, ty)
            dist, _ = self.tree.query(hyp.apply(p), k=1, distance_upper_bound=2.0 * tol)
            score = int(np.isfinite(dist).sum())
            if score > best_score:
                best, best_score = hyp, score
        return best

    def _candidates(self, stars: np.ndarray, pred: Rigid, radius: float, k: int = 3):
        p = pred.apply(stars[:, :2])
        dist, idx = self.tree.query(p, k=k, distance_upper_bound=radius)
        dist = np.atleast_2d(dist)
        idx = np.atleast_2d(idx)
        src, dst = np.nonzero(np.isfinite(dist))
        return src, idx[src, dst]

    def _triangles(self, stars: np.ndarray):
        """Triangle-invariant matching -> candidate correspondences."""
        nb = self.cfg.triangle_stars

        def build(pts):
            pts = pts[:nb]
            if len(pts) < 4:
                return np.zeros((0, 2)), np.zeros((0, 3), dtype=int)
            tree = cKDTree(pts)
            _, nn = tree.query(pts, k=min(5, len(pts)))
            tris = set()
            for row in nn:
                for comb in itertools.combinations(row, 3):
                    tris.add(tuple(sorted(comb)))
            inv, ids = [], []
            for tri in tris:
                a, b, c = pts[list(tri)]
                sides = [(np.hypot(*(b - c)), 0), (np.hypot(*(a - c)), 1), (np.hypot(*(a - b)), 2)]
                sides.sort()
                l0, l1, l2 = sides[0][0], sides[1][0], sides[2][0]
                if l0 < 5.0:
                    continue
                inv.append((l2 / l1, l1 / l0))
                # vertex opposite to shortest, middle, longest side
                ids.append([tri[sides[0][1]], tri[sides[1][1]], tri[sides[2][1]]])
            return np.array(inv), np.array(ids, dtype=int)

        inv_f, ids_f = build(stars[:, :2])
        inv_r, ids_r = build(self.ref)
        if len(inv_f) == 0 or len(inv_r) == 0:
            return np.zeros(0, int), np.zeros(0, int)
        tr = cKDTree(inv_r)
        dist, idx = tr.query(inv_f, k=1, distance_upper_bound=0.02)
        votes: Dict[Tuple[int, int], int] = {}
        for f_i, (d, r_i) in enumerate(zip(dist, idx)):
            if not np.isfinite(d):
                continue
            for a, b in zip(ids_f[f_i], ids_r[r_i]):
                votes[(int(a), int(b))] = votes.get((int(a), int(b)), 0) + 1
        if not votes:
            return np.zeros(0, int), np.zeros(0, int)
        items = sorted(votes.items(), key=lambda kv: -kv[1])[: 4 * nb]
        src = np.array([k[0] for k, _ in items], dtype=int)
        dst = np.array([k[1] for k, _ in items], dtype=int)
        return src, dst

    # -- public ------------------------------------------------------------
    def register(self, stars: np.ndarray, pred: Optional[Rigid]) -> RegResult:
        cfg = self.cfg
        if len(stars) < cfg.min_pairs:
            return RegResult(False, reason=f"only {len(stars)} catalogue stars")
        attempts = []
        if pred is not None:
            attempts.append(("predicted", pred, cfg.predict_radius))
            attempts.append(("predicted-wide", pred, cfg.max_shift))
        for name, guess, radius in attempts:
            # fast path: direct nearest neighbour with the prediction
            if name == "predicted":
                t, src, dst, rms = self._refine(stars, guess)
                if t is not None and len(src) >= cfg.min_pairs and len(src) >= 0.3 * min(len(stars), len(self.ref)):
                    return self._finish(stars, t, src, dst, rms, name)
            cs, cd = self._candidates(stars, guess, radius)
            hyp = self._ransac(stars, cs, cd)
            if hyp is not None:
                t, src, dst, rms = self._refine(stars, hyp)
                if t is not None and len(src) >= cfg.min_pairs:
                    return self._finish(stars, t, src, dst, rms, name + "+ransac")
        cs, cd = self._triangles(stars)
        hyp = self._ransac(stars, cs, cd)
        if hyp is not None:
            t, src, dst, rms = self._refine(stars, hyp)
            if t is not None and len(src) >= cfg.min_pairs:
                return self._finish(stars, t, src, dst, rms, "triangles")
        return RegResult(False, reason="no consistent star match")

    def _finish(self, stars, t: Rigid, src, dst, rms, method) -> RegResult:
        ratio = self.ref_flux[dst] / np.maximum(stars[src, 2], 1e-12)
        a = float(np.median(ratio)) if len(ratio) else 1.0
        return RegResult(True, t, int(len(src)), rms, a, method)


def _extrapolate(history: List[Tuple[Optional[float], Rigid]], when: Optional[float]) -> Optional[Rigid]:
    if not history:
        return None
    t1, r1 = history[-1]
    if len(history) < 2 or when is None or t1 is None:
        return r1
    t0, r0 = history[-2]
    if t0 is None or t1 == t0:
        return r1
    f = (when - t1) / (t1 - t0)
    f = max(-3.0, min(3.0, f))
    dth = math.atan2(math.sin(r1.theta - r0.theta), math.cos(r1.theta - r0.theta))
    return Rigid(r1.theta + f * dth, r1.tx + f * (r1.tx - r0.tx), r1.ty + f * (r1.ty - r0.ty))


def register_all(order: Sequence[int], anchor_pos: int, catalogues: Dict[int, np.ndarray],
                 times: Dict[int, Optional[float]], anchor_stars: np.ndarray, cfg,
                 progress=None) -> Dict[int, RegResult]:
    """Two chronological walks from the anchor, run in parallel."""
    reg = Registrar(anchor_stars, cfg)
    anchor_idx = order[anchor_pos]
    results: Dict[int, RegResult] = {anchor_idx: RegResult(True, Rigid(0.0, 0.0, 0.0), len(anchor_stars), 0.0, 1.0, "anchor")}
    total = len(order)
    done = [1]

    def walk(seq: List[int]):
        history: List[Tuple[Optional[float], Rigid]] = [(times.get(anchor_idx), Rigid(0.0, 0.0, 0.0))]
        out = {}
        for idx in seq:
            pred = _extrapolate(history, times.get(idx))
            res = reg.register(catalogues[idx], pred)
            out[idx] = res
            if res.ok:
                history.append((times.get(idx), res.transform))
                history = history[-2:]
            done[0] += 1
            if progress is not None:
                progress(done[0], total)
        return out

    forward = list(order[anchor_pos + 1:])
    backward = list(reversed(order[:anchor_pos]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(walk, forward), pool.submit(walk, backward)]
        for f in futs:
            results.update(f.result())
    return results
