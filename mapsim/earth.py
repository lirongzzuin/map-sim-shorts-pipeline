"""실제 위성 사진 바탕 (2026-12-26 사용자 요청: 그래픽 완성도. 잘되는 지도 쇼츠는 거의 위성 사진 위에 그린다).

- 땅: EOxCloudless 2016 (Sentinel-2 를 구름 없이 이어 붙인 것, CC BY 4.0 = 표기하면 상업 이용 가능. 2018년판부터는 비상업 전용이라 쓰지 않는다)
  표기: "EOxCloudless https://cloudless.eox.at by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2016)" → 화면 아래 출처 줄과 영상 설명
- 2016년판은 경북 동해안에 구름이 남아 있다 → 밝고 색이 옅은 곳을 찾아 같은 높이대의 맑은 곳 색으로 메운다
- 바다: 수심(지형 자료)에 따라 얕은 청록 → 깊은 남색
- 자료가 없으면 None → stage.ground 가 예전 색으로 그린다. 끄기: MAPSIM_EARTH=0
"""
from __future__ import annotations

import math, os, subprocess, urllib.request

import numpy as np

from . import grid
from .core import FFMPEG, SSD, log

DIR, CACHE, VER = SSD / "geo" / "sat", SSD / "geo" / "earth.npz", 5
URL = "https://tiles.maps.eox.at/wms?service=WMS&request=GetMap&version=1.1.1&layers=s2cloudless_3857&styles=&srs=EPSG:3857&bbox={}&width={}&height={}&format=image/jpeg"
CREDIT = "EOxCloudless https://cloudless.eox.at by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2016)"
DEEP = np.array([20., 62., 106.])         # 격자 끝과 그 밖의 먼바다 (paint.SEA 와 같게)
ROWS = 4


def fetch() -> bool:
    """격자와 똑같은 자리·크기로 네 조각을 받는다 (합쳐서 약 1MB, 한 번만)."""
    DIR.mkdir(parents=True, exist_ok=True); R = 6378137 * math.pi / 180; x0, x1, top, hh = grid.LON0 * R, (grid.LON0 + grid.W / grid.PPD) * R, grid.TOP * R, grid.H // ROWS
    for k in range(ROWS):
        f = DIR / f"s2_2016_{k}.jpg"
        if f.exists() and f.stat().st_size > 20000: continue
        b = f"{x0},{top - (k + 1) * hh / grid.PPD * R},{x1},{top - k * hh / grid.PPD * R}"
        try:
            with urllib.request.urlopen(urllib.request.Request(URL.format(b, grid.W, hh), headers={"User-Agent": "mapsim"}), timeout=90) as r: d = r.read()
        except Exception as e: log(f"위성 사진을 받지 못했어요: {type(e).__name__}"); return False          # noqa: BLE001
        if d[:2] != b"\xff\xd8": log("위성 사진 응답이 그림이 아니에요"); return False
        f.write_bytes(d)
    return True


def _read() -> np.ndarray:
    hh = grid.H // ROWS; out = np.empty((grid.H, grid.W, 3), np.float32)
    for k in range(ROWS):
        r = subprocess.run([str(FFMPEG), "-loglevel", "error", "-i", str(DIR / f"s2_2016_{k}.jpg"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        out[k * hh:(k + 1) * hh] = np.frombuffer(r, np.uint8).reshape(hh, grid.W, 3)
    return out


def _build(g: dict) -> dict:
    from scipy.ndimage import binary_dilation, gaussian_filter
    sat = _read(); el, sea, kr = g["elev"], g["sea"], g["kr"]; land = ~sea; ext = 0
    for w, e, s, n, dx, dy in grid.MOVES.values():                           # 지도책처럼 옮긴 섬은 사진도 같이 옮긴다
        a, b = grid.xy(w, n), grid.xy(e, s); x0, x1, y0, y1 = int(a[0]) + ext, int(b[0]) + ext, int(a[1]), int(b[1])
        if 0 <= x0 < x1 <= grid.W and 0 <= y0 < y1 <= grid.H: sat[y0 + dy:y1 + dy, x0 + dx:x1 + dx] = sat[y0:y1, x0:x1]
    mx, mn = sat.max(-1), sat.min(-1); cloud = binary_dilation(land & (mx > 172) & (mx - mn < 42), iterations=5) & land
    b = np.clip((np.maximum(el, 0) / 40).astype(int), 0, 40); ok = kr & ~cloud; lut = np.zeros((41, 3), np.float32)
    for i in range(41):
        m = ok & (b == i); lut[i] = np.median(sat[m], 0) if m.sum() > 500 else lut[max(0, i - 1)]
    fill = lut[b] + gaussian_filter(np.random.default_rng(1).normal(0, 1, el.shape).astype(np.float32), 1.2)[..., None] * 14
    w = gaussian_filter(cloud.astype(np.float32), 5)[..., None]; s = sat * (1 - w) + fill * w
    l = s.mean(-1, keepdims=True); s = l + (s - l) * 1.3; s = 255 * np.clip(s / 255, 0, 1) ** .72                # 어두운 사진을 화면용으로: 채도·감마
    d = np.clip(-el, 0, None).astype(np.float32); void = (el == -50.).all(1)
    if void.any() and not void.all(): y0 = int(np.argmax(void)); d[y0:] = gaussian_filter(d[max(0, y0 - 6):y0].mean(0), 40)[None]          # 지형 자료가 끝나는 남쪽 끝(-50m 로 채워진 줄)은 마지막 줄의 수심을 이어 붙인다 (가로 띠가 보이지 않게)
    for w_, e_, s_, n_, dx, dy in grid.MOVES.values():                       # 옮긴 상자 안의 수심은 둘레 값으로 (상자 자국이 보이지 않게)
        a, b2 = grid.xy(w_, n_), grid.xy(e_, s_); x0, x1, y0, y1 = int(a[0]) + dx, int(b2[0]) + dx, int(a[1]) + dy, int(b2[1]) + dy
        if 2 <= x0 < x1 <= grid.W - 2 and 2 <= y0 < y1 <= grid.H - 2: d[y0:y1, x0:x1] = np.median(np.concatenate([d[y0 - 2, x0:x1], d[y1 + 1, x0:x1], d[y0:y1, x0 - 2], d[y0:y1, x1 + 1]]))
    d = gaussian_filter(d, 2); k = (1 - np.exp(-d / 55.))[..., None]; k2 = (1 - np.exp(-d / 900.))[..., None]
    sc = (np.array([46, 128, 160]) * (1 - k) + np.array([20, 62, 112]) * k) * (1 - k2 * .45)
    yy, xx = np.mgrid[0:grid.H, 0:grid.W]; edge = np.clip(np.minimum(np.minimum(xx, grid.W - 1 - xx), np.minimum(yy, grid.H - 1 - yy)) / 140., 0, 1)[..., None]   # 격자 끝에서는 먼바다 색으로 이어지게
    sc = DEEP * (1 - edge) + sc * edge
    return {"land": s.clip(0, 255).astype(np.uint8), "sea": sc.clip(0, 255).astype(np.uint8), "cloud": np.float32(cloud[kr].mean()), "ver": np.int32(VER)}


_mem = None


def on() -> bool: return os.environ.get("MAPSIM_EARTH") != "0" and CACHE.exists()


def load(g: dict) -> dict | None:
    """{'land': (H,W,3) 음영 넣기 전 땅 색, 'sea': (H,W,3) 바다 색} 또는 None."""
    global _mem
    if os.environ.get("MAPSIM_EARTH") == "0": return None
    if _mem is not None: return _mem
    try:
        if CACHE.exists():
            z = np.load(CACHE)
            if int(z["ver"]) == VER: _mem = {k: z[k] for k in ("land", "sea")}; return _mem
        if not fetch(): return None
        z = _build(g); np.savez_compressed(CACHE, **z); log(f"위성 바탕 준비 (구름 메운 땅 {float(z['cloud']) * 100:.0f}%)"); _mem = {k: z[k] for k in ("land", "sea")}; return _mem
    except Exception as e: log(f"위성 바탕을 쓸 수 없어 예전 색으로 그립니다: {type(e).__name__}: {e}"); return None          # noqa: BLE001
