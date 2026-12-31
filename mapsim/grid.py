"""한국 지형·행정구역 격자. 외장 SSD 의 원자료(타일·경계)에서 한 번 만들어 geo/grid.npz 에 둔다.

웹 메르카토르(모양이 찌그러지지 않는 도법) 위 2160×3840 칸(완성 화면 1080×1920 의 2배). 한 칸은 약 250m.
넓이를 잴 때는 위도 보정(cos²)을 한다. 멀리 있는 섬은 지도책처럼 상자에 넣어 가까이 옮긴다 (MOVES).
"""
from __future__ import annotations

import json, math, re, subprocess
from pathlib import Path

import numpy as np
from numba import njit

from .core import FFMPEG, SSD

W, H = 2160, 3840
PPD = 360.0                      # 경도 1도 = 360칸
LON0 = 127.82 - W / 2 / PPD      # 화면 가운데 = 동경 127.82
merc = lambda la: math.degrees(math.asinh(math.tan(math.radians(la))))
TOP = merc(38.62) + 780 / PPD    # 북위 38.62도(고성 북쪽 끝)가 세로 780칸(완성 화면 390)에 오게
# (원래 경도 서·동, 위도 남·북, 옮길 칸 수 x, y)  상자 안의 바다까지 함께 옮긴다
MOVES = {"울릉도": (130.76, 130.96, 37.42, 37.58, -520, -100), "독도": (131.80, 131.93, 37.20, 37.28, -780, -60), "백령도·대청도": (124.55, 124.80, 37.70, 38.02, 290, 330)}
NAMES = SSD / "geo" / "sgg.json"


def xy(lon, lat):
    m = np.degrees(np.arcsinh(np.tan(np.radians(lat))))
    return (np.asarray(lon) - LON0) * PPD, (TOP - m) * PPD


SIDO = {"서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천", "대전광역시": "대전", "울산광역시": "울산", "전남광주통합특별시": "광주", "강원특별자치도": "강원", "경상남도": "경남"}


def unit(name: str, sido: str) -> tuple[str, str]:
    """(겹치지 않는 이름, 지도에 쓸 짧은 이름). 일반 시의 구는 시로 합치고, 자치구와 고성군은 시도를 앞에 붙인다."""
    if m := re.match(r"(.+시).+구$", name): name = m[1]
    if name.endswith("구") or name == "고성군": return f"{SIDO[sido]} {name}", name
    return name, name


def _tiles() -> tuple[np.ndarray, int, int]:
    d = SSD / "geo" / "tiles9"; fs = [f for f in d.glob("[0-9]*.png")]
    k = {tuple(map(int, f.stem.split("_"))): f for f in fs}; x0, y0 = min(a for a, _ in k), min(b for _, b in k); x1, y1 = max(a for a, _ in k), max(b for _, b in k)
    big = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.float32)
    for (x, y), f in k.items():
        r = subprocess.run([str(FFMPEG), "-loglevel", "error", "-i", str(f), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        a = np.frombuffer(r, np.uint8).reshape(256, 256, 3).astype(np.float32); big[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256] = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
    return big, x0 * 256, y0 * 256


@njit(cache=True)
def _fill(out, px, py, ptr, val):
    """다각형(구멍 포함) 칠하기: 줄마다 교차점을 찾아 홀짝으로 채운다."""
    ymin, ymax = max(0, int(np.floor(py.min()))), min(out.shape[0] - 1, int(np.ceil(py.max())))
    buf = np.empty(4096)
    for y in range(ymin, ymax + 1):
        c = y + .5; n = 0
        for r in range(len(ptr) - 1):
            for i in range(ptr[r], ptr[r + 1] - 1):
                a, b = py[i], py[i + 1]
                if (a <= c) != (b <= c) and n < 4096:
                    buf[n] = px[i] + (c - a) / (b - a) * (px[i + 1] - px[i]); n += 1
        s = np.sort(buf[:n])
        for j in range(0, n - 1, 2):
            for x in range(max(0, int(np.ceil(s[j] - .5))), min(out.shape[1] - 1, int(np.floor(s[j + 1] - .5))) + 1): out[y, x] = val


def build() -> dict:
    big, ox, oy = _tiles(); from scipy.ndimage import map_coordinates
    ext = 1300                                              # 옮겨 올 섬까지 담는 넓은 판
    gx = np.arange(-ext, W + ext); gy = np.arange(H)
    lon = LON0 + (gx + .5) / PPD; m = TOP - (gy + .5) / PPD
    tx = (lon + 180) / 360 * 512 * 256 - ox - .5; ty = (180 - m) / 360 * 512 * 256 - oy - .5
    yy, xx = np.meshgrid(ty, tx, indexing="ij"); elev = map_coordinates(big, [yy, xx], order=1, mode="constant", cval=-50).astype(np.float32)
    g = json.loads((SSD / "geo" / "adm.geojson").read_text(encoding="utf-8")); p0 = g["features"][0]["properties"]
    codes: dict = {}; sid = np.full(elev.shape, -1, np.int16)
    for f in g["features"]:
        p = f["properties"]; key, nm = unit(p["sggnm"], p["sidonm"])
        if key not in codes: codes[key] = {"id": len(codes), "name": key, "short": nm, "sido": p["sidonm"]}
        i = codes[key]["id"]; geo = f["geometry"]
        for poly in ([geo["coordinates"]] if geo["type"] == "Polygon" else geo["coordinates"]):
            xs, ys, ptr = [], [], [0]
            for ring in poly:
                r = np.asarray(ring, float)[:, :2]; x, y = xy(r[:, 0], r[:, 1]); xs.append(x + ext); ys.append(y); ptr.append(ptr[-1] + len(x))
            _fill(sid, np.concatenate(xs), np.concatenate(ys), np.array(ptr), i)
    for lo, la, top in ((131.8650, 37.2417, 168), (131.8695, 37.2394, 98)):   # 독도 서도·동도: 한 칸보다 작아 격자에서 사라지므로 실제 자리와 높이로 넣는다
        x, y = xy(lo, la); x, y = int(x) + ext, int(y); elev[y - 1:y + 1, x - 1:x + 1] = np.maximum(elev[y - 1:y + 1, x - 1:x + 1], top); sid[y - 1:y + 1, x - 1:x + 1] = codes["울릉군"]["id"]
    boxes = []
    for name, (w, e, s, n, dx, dy) in MOVES.items():
        a, b = xy(w, n), xy(e, s); x0, x1, y0, y1 = int(a[0]) + ext, int(b[0]) + ext, int(a[1]), int(b[1])
        E, S = elev[y0:y1, x0:x1].copy(), sid[y0:y1, x0:x1].copy()
        sid[y0:y1, x0:x1] = -1
        # 옮겨 갈 자리에 다른 땅이 있으면 안 된다
        assert (sid[y0 + dy:y1 + dy, x0 + dx:x1 + dx] < 0).all(), f"{name} 상자가 다른 땅과 겹쳐요"
        elev[y0 + dy:y1 + dy, x0 + dx:x1 + dx], sid[y0 + dy:y1 + dy, x0 + dx:x1 + dx] = E, S
        boxes.append([x0 + dx - ext, y0 + dy, x1 + dx - ext, y1 + dy])
    elev, sid = elev[:, ext:-ext], sid[:, ext:-ext]
    lat = np.degrees(np.arctan(np.sinh(np.radians(m)))); km2 = (111.32 / PPD * np.cos(np.radians(lat))) ** 2   # 칸 하나의 넓이
    out = sorted(codes.values(), key=lambda c: c["id"]); ys, xs = np.nonzero(sid >= 0); v = sid[ys, xs]
    A = np.bincount(v, km2[ys], len(out))
    for c in out: c["km2"] = round(float(A[c["id"]]), 1)
    np.savez(SSD / "geo" / "grid.npz", elev=elev, sid=sid, km2=km2.astype(np.float32), boxes=np.array(boxes)); NAMES.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return {"시군구": len(out), "넓이합": round(float(A.sum())), "최고": float(elev[sid >= 0].max()), "속성": p0, "빈 곳": [c["name"] for c in out if c["km2"] == 0]}


def load() -> dict:
    z = np.load(SSD / "geo" / "grid.npz"); return {**{k: z[k] for k in z.files}, "sgg": json.loads(NAMES.read_text(encoding="utf-8"))}
