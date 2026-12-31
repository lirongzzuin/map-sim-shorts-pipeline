"""말과 화면 대조 (2026-12-25 사용자 요청: 영상과 대본이 다른 곳이 없는지 검증).
대본의 각 장면이 끝나는 진행 값(to)에서 시뮬레이션을 실제로 돌려, 그때 화면 숫자판·탈락 여부·카메라와 그 장면의 말을 맞춰 본다.
- 오류(제작 중단): 말한 숫자가 그 장면의 숫자판 범위 밖, 아직 탈락하지 않은 곳을 탈락했다고 함(또는 반대), 걷기에서 닿는 날이 다름, 우승한 곳이 다름
- 주의(기록만): 말하는 동네가 그 장면 화면 밖에 있음
소리가 대본과 같은지는 qa 의 받아쓰기 대조가, 대본이 계산과 같은지는 write 의 검사가 따로 본다."""
from __future__ import annotations

import math, re

import numpy as np

from . import paint, sims
from .stage import KINDS

UNIT = {"flood": {"미터": "해수면", "m": "해수면", "곳": "남은 곳"}, "coast": {"km": "파고든 거리", "곳": "남은 곳"}, "walk": {"일째": "걸은 지", "곳": "닿은 곳"}, "war": {}, "rain": {}, "world": {"개": "올린 나라", "%": "채운 땅"}}
OUT, IN = re.compile(r"탈락|잠기|잠깁|잠겼|빠졌|빠지"), re.compile(r"버텼|버팁|남아|남았")
num = lambda s: int(re.sub(r"\D", "", s) or 0)


def check(ep: dict, g: dict | None = None) -> tuple[list[str], list[str]]:
    from .make import ALL
    g = g or sims.load(); N = [c["name"] for c in g["sgg"]]; by = sorted(range(len(N)), key=lambda i: -len(N[i])); st = KINDS[ep["sim"]](g, ep); bad, note = [], []; a = ep.get("from", 0); total = None; t = 0.
    for k, x in enumerate(ep["scenes"], 1):
        seen: dict[str, list[int]] = {}
        for p in np.linspace(a, x["to"], 6):                                   # 이 장면 동안 숫자판이 보여 주는 값들
            t += .2; board = st.frame(float(p), t)[3]
            for name, val in board: seen.setdefault(name, []).append(num(val))
        if total is None and "남은 곳" in seen: total = seen["남은 곳"][0]
        c = x.get("cam") or {}; i = N.index(c["at"]) if c.get("at") in N else None; cam = (g["cx"][i], g["cy"][i], c["z"]) if i is not None else (ALL[0], ALL[1], c.get("z", ALL[2]))
        for line in x["say"]:
            here = []; rest = line
            for j in by:                                                         # 긴 이름부터 찾아서 '서구' 같은 짧은 이름이 잘못 걸리지 않게
                if N[j] in rest: here.append(j); rest = rest.replace(N[j], " ")
            for m in re.finditer(r"(\d[\d,]*)\s*(미터|km|m|곳|일째|개국|개|%)(씩)?", line):
                key = UNIT[ep["sim"]].get(m[2]); v = num(m[1])
                if not key or m[3] or key not in seen or v in getattr(st, "free", ()): continue
                lo, hi = min(seen[key]), max(seen[key]); ok = lo - 1 <= v <= hi + 1 or (m[2] == "곳" and total is not None and lo - 1 <= total - v <= hi + 1) or (m[2] == "%" and lo - 1 <= 100 - v <= hi + 1)
                if not ok: bad.append(f"장면 {k} '{line}': {m[0]} 라고 말하지만 이 장면의 화면 숫자({key})는 {lo}~{hi}")
            if ep["sim"] in ("flood", "coast") and not re.search(r"\?$", line.strip()):
                for j in here:
                    h = float(st.half[j])
                    if OUT.search(line) and not IN.search(line) and h > x["to"] + 1: bad.append(f"장면 {k} '{line}': {N[j]} 은 이 장면({x['to']:g})에서 아직 남아 있음 (실제 {h:.0f})")
                    if IN.search(line) and not OUT.search(line) and h < x["to"] - 1.5: bad.append(f"장면 {k} '{line}': {N[j]} 은 이미 {h:.0f} 에서 탈락했음")
            if ep["sim"] == "walk" and len(d := re.findall(r"(\d+)일째", line)) == 1 and "아직" not in line and not line.strip().endswith("?"):
                for j in here:
                    day = max(1, math.ceil(float(st.half[j]) - 1e-6))
                    if day != int(d[0]): bad.append(f"장면 {k} '{line}': {N[j]} 은 실제로 {day}일째에 닿음")
            if ep["sim"] == "world" and not line.strip().endswith("?"):
                for i, nm in enumerate(st.names):
                    if nm not in line or any(nm != o and nm in o and o in line for o in st.names): continue
                    if i + 1 > x["to"] + .5: bad.append(f"장면 {k} '{line}': {nm} 은(는) {i + 1}번째라 이 장면({x['to']:g})에서는 아직 안 올라감")
                    if len(d := re.findall(r"(\d+)번째", line)) == 1 and int(d[0]) != i + 1: bad.append(f"장면 {k} '{line}': {nm} 은(는) 실제로 {i + 1}번째")
            if ep["sim"] == "war" and re.search(r"우승|통일|전부 가졌|다 가졌", line) and here and N[st.w["winner"]] not in line: bad.append(f"장면 {k} '{line}': 실제 우승은 {N[st.w['winner']]}")
            for j in here:
                px, py = paint.project(g["cx"][j], g["cy"][j], 0, cam)
                if not (20 < px < 1060 and 330 < py < 1700): note.append(f"장면 {k} '{line}': {N[j]} 이 화면 밖 (카메라 {c.get('at', '전국')})")
        if x.get("big") and ep["sim"] == "war" and (w := [n for n in N if n in x["big"]]) and N[st.w["winner"]] not in w: bad.append(f"장면 {k} 큰 글자 '{x['big']}': 실제 우승은 {N[st.w['winner']]}")
        a = x["to"]
    return bad, note
