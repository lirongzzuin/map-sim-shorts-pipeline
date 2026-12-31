"""그리기: 격자 색 → 기울여 본 입체 지도 → 글자 얹기. 모두 numba (GPU·외부 그림 라이브러리 없음)."""
from __future__ import annotations

import json, subprocess, tempfile
from pathlib import Path

import numpy as np
from numba import njit, prange

from . import grid
from .core import FFMPEG, ROOT

W, H = grid.W, grid.H
TILT, EXAG = .86, 1 / 250 * 11       # 남북을 눕혀 본 비율, 1m 를 몇 칸으로 세울지(실제의 11배)
SEA, NORTH = np.array([20, 62, 106]), np.array([58, 64, 78])
SOFT = 1.                            # 색에 미리 넣는 음영의 세기. Blender 로 그릴 때는 낮춘다 (blender.SOFT)


def shade(elev: np.ndarray) -> np.ndarray:
    """북서쪽에서 비추는 빛. 산줄기가 보이게 두 가지 굵기를 섞는다."""
    from scipy.ndimage import gaussian_filter
    out = np.zeros(elev.shape, np.float32)
    for s, k in ((0, .55), (4, .45)):
        e = gaussian_filter(elev, s) if s else elev; gy, gx = np.gradient(e / 250 * (3.2 if not s else 6)); n = np.sqrt(gx * gx + gy * gy + 1); out += k * ((gx * .55 + gy * .55 + .63) / n)
    return (1 + (np.clip(.42 + out * .95, .32, 1.35) - 1) * SOFT).astype(np.float32)


@njit(cache=True)
def edges(sid):
    """시·군·구 경계 칸."""
    h, w = sid.shape; o = np.zeros((h, w), np.uint8)
    for y in range(h - 1):
        for x in range(w - 1):
            a = sid[y, x]
            if a >= 0 and ((sid[y, x + 1] != a and sid[y, x + 1] >= 0) or (sid[y + 1, x] != a and sid[y + 1, x] >= 0)): o[y, x] = 1
    return o


@njit(parallel=True, cache=True, fastmath=True)
def view(col, hgt, cx, cy, z, OW, OH, ss, base=0., br=18., bg=44., bb=84.):
    """기울여 본 화면. 세로줄마다 앞(남)에서 뒤(북)로 가며 가려지지 않은 만큼 칠한다. ss 배로 그려 줄여서 계단을 없앤다."""
    h, w = hgt.shape; out = np.zeros((OH, OW, 3), np.uint8); BW, BH = OW * ss, OH * ss; k = 2160. / OW / ss / z   # 화면 한 칸 = 격자 k 칸
    for X in prange(OW):
        acc = np.zeros((OH, 3), np.float32)
        for sx in range(ss):
            gx = cx + ((X * ss + sx + .5) - BW / 2) * k; low = BH
            x0 = int(np.floor(gx)); fx = gx - x0
            step = min(1., k * .9); gy = cy + (BH / 2 * k + 90) / TILT
            while low > 0 and gy > -4000:
                yi = int(np.floor(gy)); inside = 0 <= yi < h - 1 and 0 <= x0 < w - 1
                if inside:
                    fy = gy - yi; e = (hgt[yi, x0] * (1 - fx) + hgt[yi, x0 + 1] * fx) * (1 - fy) + (hgt[yi + 1, x0] * (1 - fx) + hgt[yi + 1, x0 + 1] * fx) * fy
                else: e = base
                sy = int(BH / 2 + ((gy - cy) * TILT - e * EXAG) / k)
                if sy < low:
                    a = max(0, sy)
                    if inside:
                        r = (col[yi, x0, 0] * (1 - fx) + col[yi, x0 + 1, 0] * fx) * (1 - fy) + (col[yi + 1, x0, 0] * (1 - fx) + col[yi + 1, x0 + 1, 0] * fx) * fy
                        g = (col[yi, x0, 1] * (1 - fx) + col[yi, x0 + 1, 1] * fx) * (1 - fy) + (col[yi + 1, x0, 1] * (1 - fx) + col[yi + 1, x0 + 1, 1] * fx) * fy
                        b = (col[yi, x0, 2] * (1 - fx) + col[yi, x0 + 1, 2] * fx) * (1 - fy) + (col[yi + 1, x0, 2] * (1 - fx) + col[yi + 1, x0 + 1, 2] * fx) * fy
                    else: r, g, b = br, bg, bb
                    for q in range(a, low):
                        o = q // ss; acc[o, 0] += r; acc[o, 1] += g; acc[o, 2] += b
                    low = a
                    if sy <= 0: break
                gy -= step
        for y in range(OH):
            for c in range(3): out[y, X, c] = np.uint8(min(255., acc[y, c] / (ss * ss)))
    return out


def project(gx, gy, e, cam, OW=1080, OH=1920):
    cx, cy, z = cam; k = 2160. / OW / z; return OW / 2 + (gx - cx) / k, OH / 2 + ((gy - cy) * TILT - e * EXAG) / k


@njit(cache=True, fastmath=True)
def blit(im, sp, x, y, a, k):
    """글자 조각(미리 곱한 RGBA)을 k 배 크기, a 진하기로 얹는다. x·y 는 가운데."""
    h, w = sp.shape[:2]; tw, th = int(w * k), int(h * k); x0, y0 = int(x - tw / 2), int(y - th / 2)
    for yy in range(max(0, -y0), min(th, im.shape[0] - y0)):
        for xx in range(max(0, -x0), min(tw, im.shape[1] - x0)):
            u, v = min(w - 1.001, max(0., (xx + .5) / k - .5)), min(h - 1.001, max(0., (yy + .5) / k - .5)); i, j = int(u), int(v); fu, fv = u - i, v - j
            al = ((sp[j, i, 3] * (1 - fu) + sp[j, i + 1, 3] * fu) * (1 - fv) + (sp[j + 1, i, 3] * (1 - fu) + sp[j + 1, i + 1, 3] * fu) * fv) / 255 * a
            if al <= 0: continue
            for c in range(3):
                s = ((sp[j, i, c] * (1 - fu) + sp[j, i + 1, c] * fu) * (1 - fv) + (sp[j + 1, i, c] * (1 - fu) + sp[j + 1, i + 1, c] * fu) * fv) * a
                im[y0 + yy, x0 + xx, c] = np.uint8(min(255., im[y0 + yy, x0 + xx, c] * (1 - al) + s))


def sprites(items: list[tuple[str, str]]) -> list[np.ndarray]:
    """[(html, class)] → 글자 조각들."""
    with tempfile.TemporaryDirectory() as d:
        s, o = Path(d) / "i.json", Path(d) / "o.png"; s.write_text(json.dumps([{"html": h, "cls": c} for h, c in items], ensure_ascii=False), encoding="utf-8")
        r = subprocess.run(["node", str(ROOT / "web/sprites.mjs"), str(s), str(o)], capture_output=True, text=True, timeout=90)
        if r.returncode: raise RuntimeError("글자 그리기 실패: " + r.stderr[-400:])
        j = json.loads(r.stdout); b = subprocess.run([str(FFMPEG), "-loglevel", "error", "-i", str(o), "-f", "rawvideo", "-pix_fmt", "rgba", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(b, np.uint8).reshape(j["h"], 2000, 4).astype(np.float32); a[..., :3] *= a[..., 3:] / 255
    return [a[y:y + h, x:x + w].copy() for x, y, w, h in j["r"]]
