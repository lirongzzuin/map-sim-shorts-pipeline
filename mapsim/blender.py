"""Blender 로 지형 그리기 (2026-12-25 사용자 요청: 완성도). 화면 없이(`Blender -b`) 한 번 띄워 두고 장면마다 색·높이·카메라를 보내 한 장씩 받는다.
- 진짜 햇빛·그림자·물 반사·빛나는 선(강줄기, 땅이 넘어가는 순간)을 Blender 가, 번짐·가장자리 어둡게는 여기서 한다
- Blender 가 없거나 중간에 죽으면 Failed → make.build 가 예전 그리기(paint.view)로 다시 만든다
- 끄기: MAPSIM_ENGINE=numpy"""
from __future__ import annotations

import json, os, shutil, subprocess, tempfile, zlib
from pathlib import Path

import numpy as np

from . import paint
from .core import ROOT, log

APP = Path(os.environ.get("MAPSIM_BLENDER") or "/Applications/Blender.app/Contents/MacOS/Blender")
LOOK = {"sun": 5., "elev": 57., "amb": .34, "sat": 1.15, "val": .9, "glow": 1.5, "samples": 12}
SOFT = .4                          # Blender 가 빛을 계산하므로 색에 미리 넣는 음영은 이만큼만 (잔 산줄기가 살게)


class Failed(RuntimeError): pass


def wanted() -> bool: return os.environ.get("MAPSIM_ENGINE", "blender") != "numpy" and APP.exists()


class Scene:
    def __init__(s, OW=1080, OH=1920, look=None):
        s.d = Path(tempfile.mkdtemp(prefix="mapsim-bl-")); s.OW, s.OH = OW, OH; s.sig = [None, None]; s.n = 0
        s.p = subprocess.Popen([str(APP), "-b", "--factory-startup", "--python", str(ROOT / "scripts" / "terrain.py"), "--", str(s.d), str(paint.H), str(paint.W), str(OW), str(OH), str(paint.TILT), str(paint.EXAG), json.dumps({**LOOK, **(look or {}), "sea": paint.SEA.tolist()})],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        s.fmt = s.wait("READY").split()[-1]; s.rgba = np.empty((paint.H, paint.W, 4), np.uint8)
        yy, xx = np.mgrid[0:OH, 0:OW].astype(np.float32); s.vig = (1 - .34 * np.clip((((xx - OW / 2) / (OW * .78)) ** 2 + ((yy - OH / 2) / (OH * .66)) ** 2), 0, 1) ** 1.5)[..., None].astype(np.float32)

    def wait(s, word):
        while True:
            line = s.p.stdout.readline()
            if not line: s.close(); raise Failed("Blender 가 멈췄어요")
            if line.startswith("@@" + word): return line.strip()

    def frame(s, col, emit, hgt, base, cam, t):
        """격자 색(H,W,3)·빛나는 정도(H,W | None)·높이(H,W)·수면 높이 → 화면(OH,OW,3)."""
        A = lambda x, k: zlib.adler32(np.ascontiguousarray(x[::k, ::k])); a = A(col, 6) ^ (A(emit, 6) if emit is not None else 0); b = A(hgt, 8); new = [a != s.sig[0], b != s.sig[1]]; s.sig = [a, b]
        if new[0]: s.rgba[..., :3] = col[::-1]; s.rgba[..., 3] = emit[::-1] if emit is not None else 0; s.rgba.tofile(s.d / "col.raw")
        if new[1]: np.ascontiguousarray(hgt[::2, ::2][:paint.H // 2, :paint.W // 2]).tofile(s.d / "hgt.raw")
        try: s.p.stdin.write(f"{s.n} {cam[0]} {cam[1]} {cam[2]} {base} {t} {int(new[0])} {int(new[1])}\n"); s.p.stdin.flush()
        except OSError: s.close(); raise Failed("Blender 가 멈췄어요")
        s.wait(f"OK {s.n}"); s.n += 1; raw = np.fromfile(s.d / "out", np.uint8); n = s.OW * s.OH * 3
        im = raw[len(raw) - n:].reshape(s.OH, s.OW, 3)[::-1, :, ::-1] if s.fmt == "BMP" else raw[18:18 + n].reshape(s.OH, s.OW, 3)[::-1, :, ::-1]
        return finish(im.astype(np.float32), s.vig)

    def close(s):
        try: s.p.stdin.write("Q\n"); s.p.stdin.flush(); s.p.wait(timeout=20)
        except Exception: s.p.kill()          # noqa: BLE001
        shutil.rmtree(s.d, ignore_errors=True)


def finish(f, vig):
    """밝은 곳이 살짝 번지게 + 가장자리를 어둡게 (글자를 얹기 전)."""
    from scipy.ndimage import gaussian_filter
    hi = np.clip(f[::4, ::4] - 205, 0, None); hi = gaussian_filter(hi, (5, 5, 0)); f += np.repeat(np.repeat(hi, 4, 0), 4, 1)[:f.shape[0], :f.shape[1]] * 1.6
    return np.ascontiguousarray(np.clip(f * vig, 0, 255).astype(np.uint8))


def start(**k):
    if not wanted(): return None
    try: return Scene(**k)
    except Exception as e: log(f"Blender 를 쓸 수 없어 예전 방식으로 그립니다: {e}"); return None       # noqa: BLE001
