"""시뮬레이션. 실제 지형과 행정구역 위에서 계산하고, 화면에 말할 사실(facts)도 여기서만 나온다.

- field: 칸마다 '언제 바뀌는가' 값 하나 (해수면·걸어서 번지기·바다에서의 거리·산 깎기). 화면은 값 <= 지금 인 칸을 바꿔 그리면 된다.
- flow : 칸마다 물이 흘러갈 다음 칸과 도착하는 바다.
- war  : 땅따먹기. 무작위이고 seed 로 똑같이 다시 만들 수 있다.
"""
from __future__ import annotations

import heapq

import numpy as np
from numba import njit

from . import grid
from .core import SSD

W, H = grid.W, grid.H
DX = np.array([1, 1, 0, -1, -1, -1, 0, 1]); DY = np.array([0, 1, 1, 1, 0, -1, -1, -1])


@njit(cache=True)
def _push(hk, hi, n, k, i):
    j = n
    while j > 0:
        p = (j - 1) >> 1
        if hk[p] <= k: break
        hk[j], hi[j] = hk[p], hi[p]; j = p
    hk[j], hi[j] = k, i; return n + 1


@njit(cache=True)
def _pop(hk, hi, n):
    k0, i0 = hk[0], hi[0]; n -= 1; k, i = hk[n], hi[n]; j = 0
    while True:
        c = 2 * j + 1
        if c >= n: break
        if c + 1 < n and hk[c + 1] < hk[c]: c += 1
        if hk[c] >= k: break
        hk[j], hi[j] = hk[c], hi[c]; j = c
    hk[j], hi[j] = k, i; return k0, i0, n


@njit(cache=True)
def _flood(elev, sea):
    """바다에서 번져 들어오는 물이 처음 닿는 해수면 높이(웅덩이 채우기)와, 물이 흘러 나가는 다음 칸."""
    h, w = elev.shape; out = np.full(h * w, np.inf, np.float32); nxt = np.full(h * w, -1, np.int32); done = np.zeros(h * w, np.bool_)
    hk = np.empty(h * w * 2, np.float64); hi = np.empty(h * w * 2, np.int32); n = 0
    for i in range(h * w):
        if sea[i // w, i % w]: out[i] = 0; n = _push(hk, hi, n, 0., i)
    order = 0
    while n:
        k, i, n = _pop(hk, hi, n)
        if done[i]: continue
        done[i] = True; y, x = i // w, i % w
        for d in range(8):
            yy, xx = y + DY[d], x + DX[d]
            if 0 <= yy < h and 0 <= xx < w:
                j = yy * w + xx
                if done[j] or out[j] < np.inf: continue
                order += 1; e = max(elev[yy, xx], out[i]); out[j] = e; nxt[j] = i
                n = _push(hk, hi, n, e + order * 1e-10, j)      # 같은 높이면 먼저 닿은 쪽부터 (평지에서도 길이 이어지게)
    return out.reshape(h, w), nxt


@njit(cache=True)
def _walk(elev, land, src, cell):
    """걸어서 걸리는 시간(시간). Tobler 의 보행 속도식. 물은 못 건넌다."""
    h, w = elev.shape; out = np.full(h * w, np.inf, np.float32); hk = np.empty(h * w * 4, np.float64); hi = np.empty(h * w * 4, np.int32); n = 0
    for i in src: out[i] = 0; n = _push(hk, hi, n, 0., i)
    while n:
        k, i, n = _pop(hk, hi, n)
        if k > out[i] + 1e-6: continue
        y, x = i // w, i % w
        for d in range(8):
            yy, xx = y + DY[d], x + DX[d]
            if 0 <= yy < h and 0 <= xx < w and land[yy, xx]:
                m = cell[y] * (1.41421356 if d & 1 else 1.); s = (elev[yy, xx] - elev[y, x]) / (m * 1000); t = k + m / (6 * np.exp(-3.5 * abs(s + .05))); j = yy * w + xx
                if t < out[j] - 1e-6: out[j] = t; n = _push(hk, hi, n, t, j)
    return out.reshape(h, w)


def load() -> dict:
    """격자 + 자주 쓰는 계산(처음 한 번만, SSD 에 보관)."""
    g = grid.load(); f = SSD / "geo" / "base.npz"
    if not f.exists():
        from scipy.ndimage import label
        lab, _ = label((g["elev"] <= 0) & (g["sid"] < 0)); n = np.bincount(lab.ravel()); n[0] = 0
        sea = np.isin(lab, np.where(n > 20000)[0])            # 큰 바다와 이어진 칸만 (해수면보다 낮은 간척지는 땅)
        fl, nxt = _flood(g["elev"], sea); np.savez(f, sea=sea, flood=fl, nxt=nxt)
    z = np.load(f); g.update({k: z[k] for k in z.files}); g["kr"] = g["sid"] >= 0
    ys, xs = np.nonzero(g["kr"]); v = g["sid"][ys, xs]; n = np.bincount(v, minlength=len(g["sgg"]))
    g["cx"], g["cy"] = np.bincount(v, xs) / n, np.bincount(v, ys) / n; return g


def half(g: dict, f: np.ndarray, q=50) -> np.ndarray:
    """시·군·구마다 땅의 q% 가 바뀌는 순간의 값."""
    v = g["sid"][g["kr"]]; x = f[g["kr"]]; o = np.lexsort((x, v)); v, x = v[o], x[o]; s = np.searchsorted(v, np.arange(len(g["sgg"]))); e = np.append(s[1:], len(v))
    return np.array([x[min(b - 1, a + int((b - a) * q / 100))] for a, b in zip(s, e)])


# 해수면 편의 무대(편의 start). 전국 편(flood1)의 48시간 조회가 다른 편의 8배라 같은 계산을 권역별로 잇는다 (2026-12-30, docs/PLAN.md 19번)
AREAS = {"수도권": ("서울특별시", "인천광역시", "경기도"), "영남": ("부산광역시", "대구광역시", "울산광역시", "경상북도", "경상남도"), "호남": ("전남광주통합특별시", "전북특별자치도"), "충청": ("대전광역시", "세종특별자치시", "충청북도", "충청남도")}


def area(g: dict, name: str | None) -> np.ndarray:
    """권역에 드는 시·군·구(참/거짓). 이름이 없으면 전국."""
    return np.array([not name or c["sido"] in AREAS[name] for c in g["sgg"]])


def neighbors(g: dict) -> np.ndarray:
    """맞닿은 시·군·구. 떨어진 섬(육지와 안 이어진 묶음)은 가장 가까운 곳과 뱃길로 잇는다."""
    s = g["sid"]; n = len(g["sgg"]); A = np.zeros((n, n), bool)
    for k in range(1, 9):                                       # 강 하나를 사이에 둔 경계도 이웃
        for a, b in ((s[:, :-k], s[:, k:]), (s[:-k], s[k:])):
            m = (a != b) & (a >= 0) & (b >= 0); A[a[m], b[m]] = True
    A |= A.T
    while True:
        seen = np.zeros(n, bool); st = [0]; seen[0] = True
        while st:
            i = st.pop()
            for j in np.where(A[i] & ~seen)[0]: seen[j] = True; st.append(j)
        if seen.all(): return A
        P = [(np.hypot(g["cx"][i] - g["cx"][j], g["cy"][i] - g["cy"][j]), i, j) for i in np.where(seen)[0] for j in np.where(~seen)[0]]
        _, i, j = min(P); A[i, j] = A[j, i] = True


RULES = {"넓이": "땅이 넓을수록 유리", "뒤집기": "땅이 좁을수록 유리", "높이": "평균 높이가 높은 동네일수록 유리", "반반": "언제나 반반"}


def war(g: dict, seed: int, rule="넓이") -> dict:
    """땅따먹기: 매 판 무작위로 뽑힌 곳이 맞닿은 곳 하나와 겨룬다. 이길 확률은 규칙(RULES)이 정하고, 지면 땅이 통째로 넘어간다."""
    hi = np.maximum(1, np.bincount(g["sid"][g["kr"]], np.maximum(0, g["elev"][g["kr"]]), len(g["sgg"])) / np.bincount(g["sid"][g["kr"]], minlength=len(g["sgg"])))
    r = np.random.default_rng(seed); n = len(g["sgg"]); A = neighbors(g); a = np.array([c["km2"] for c in g["sgg"]]); own = np.arange(n); log = []
    while len(alive := np.unique(own)) > 1:
        i = r.choice(alive); near = np.unique(own[A[own == i].any(0)]); near = near[near != i]
        if not len(near): continue
        j = r.choice(near); x, y = a[own == i].sum(), a[own == j].sum(); w, l = (i, j) if r.random() < {"넓이": x / (x + y), "뒤집기": y / (x + y), "높이": hi[i] / (hi[i] + hi[j]), "반반": .5}[rule] else (j, i)
        log.append((int(w), int(l), float(min(x, y)))); own[own == l] = w
    return {"log": log, "winner": int(own[0])}


def seas(g: dict) -> np.ndarray:
    """칸마다 물이 닿는 바다: 0 서해, 1 남해, 2 동해. 강이 바다와 만나는 자리로 나눈다: 해남 땅끝 동쪽은 남해, 부산 오륙도 동쪽·북쪽은 동해, 제주 둘레는 남해."""
    nxt, sea = g["nxt"], g["sea"].ravel(); root = np.arange(len(nxt), dtype=np.int32); m = nxt >= 0; root[m] = nxt[m]
    while True:
        r2 = root[root]
        if (r2 == root).all(): break
        root = r2
    x, y = root % W, root // W; at = lambda lon, lat: [float(v) for v in grid.xy(lon, lat)]
    (ex, ny), (bx, _), (jx, jy) = at(126.52, 35.20), at(129.13, 35.2), at(126.0, 33.95)
    east = (x > bx) | ((x > at(128.3, 35)[0]) & (y < ny)); south = ~east & (((x > ex) & (y > ny)) | ((x > jx) & (y > jy)))
    return np.where(east, 2, np.where(south, 1, 0)).astype(np.int8).reshape(H, W)


def walk(g: dict, start: str) -> np.ndarray:
    """start 시·군·구 한가운데에서 걸어서 닿는 시간(시간). 큰 강은 건널 수 있다고 본다(다리), 바다는 못 건넌다."""
    i = next(k for k, c in enumerate(g["sgg"]) if c["name"] == start); m = np.argwhere(g["sid"] == i); y, x = m[((m - [g["cy"][i], g["cx"][i]]) ** 2).sum(1).argmin()]
    cell = 111.32 / grid.PPD * np.cos(np.radians(np.degrees(np.arctan(np.sinh(np.radians(grid.TOP - (np.arange(H) + .5) / grid.PPD))))))
    return _walk(g["elev"].astype(np.float64), g["kr"], np.array([y * W + x]), cell)


def inland(g: dict) -> np.ndarray:
    """바다까지의 거리(km). 남한을 둘러싼 바다만 센다. 위도에 따른 칸 크기 차이는 가운데 위도로 어림(±3%)."""
    from scipy.ndimage import distance_transform_edt as edt
    return (edt(~g["sea"]) * 111.32 / grid.PPD * np.cos(np.radians(36.3))).astype(np.float32)
