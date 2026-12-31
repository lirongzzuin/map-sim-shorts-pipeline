"""계산 결과(facts) → Claude 가 쓴 대본 → 코드 검사. 계산에 없는 숫자·지명은 통과하지 못한다."""
from __future__ import annotations

import json, re

from . import facts, sims
from .core import AIMONEY, ROOT, Stop, log
from .make import studio

EP = ROOT / "episodes"
S = {"type": "string"}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["title", "title_lines", "scenes", "description", "comment"], "properties": {
    "title": S, "title_lines": {"type": "array", "items": S, "minItems": 2, "maxItems": 2}, "description": S, "comment": S,
    "scenes": {"type": "array", "minItems": 7, "maxItems": 11, "items": {"type": "object", "additionalProperties": False, "required": ["say", "to", "by", "at", "zoom", "hl", "hold"], "properties": {
        "say": {"type": "array", "items": S, "minItems": 1, "maxItems": 2}, "to": {"type": "number"}, "by": {"type": "number"}, "at": S, "zoom": {"type": "number"}, "hl": {"type": "array", "items": S}, "hold": {"type": "number"}, "big": S}}}}}
MOOD = {"world": "bright", "war": "drive", "rain": "mystery", "walk": "bright", "flood": "mystery", "coast": "tense"}
RULES = "(공개 사본에서 뺌: 말투·구조·제목·장면 값 규칙)"
VERIFY = "(공개 사본에서 뺌: 계산 결과와 대본을 견주는 지시문)"


def check(ep: dict, F: dict, names: list[str]) -> list[str]:
    bad, blob, last = [], json.dumps(F, ensure_ascii=False), -1.
    ok = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", blob)} | {1., 2., 3.} | {float(ep.get("seed", 1)) + 1}
    for i, x in enumerate(ep["scenes"]):
        text = " ".join(x["say"])
        for n in re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")):
            if float(n) not in ok: bad.append(f"장면 {i + 1}: 계산에 없는 숫자 {n}")
        if x["to"] < last: bad.append(f"장면 {i + 1}: to 가 뒤로 감")
        last = x["to"]; a = (x.get("cam") or {}).get("at", "전국")
        if a != "전국" and a not in names: bad.append(f"장면 {i + 1}: 없는 지명 {a}")
        if any(len(s) > 48 for s in x["say"]): bad.append(f"장면 {i + 1}: 문장이 48자를 넘음")
        if re.search(r"충격|역대급|소름|경악", text): bad.append(f"장면 {i + 1}: 과장된 말")
    if abs(last - F["p_max"]) > .11: bad.append(f"마지막 to 는 {F['p_max']} 이어야 함")
    if any(len(t) > 13 for t in ep["title_lines"]): bad.append("제목 줄이 13자를 넘음")
    q = [s.strip().endswith("?") for x in ep["scenes"] for s in x["say"]]
    if q and not q[0]: bad.append("첫 문장이 질문이 아님 (규칙: 첫 문장은 화면을 보며 바로 이해되는 질문 하나)")          # 2026-12-28 첫 주간 리포트가 찾음: rain1 이 평서문으로 시작했는데 검사가 없었다
    if not 3 <= sum(q) <= 5: bad.append(f"질문이 {sum(q)}개 (3~5개여야 함: 여자 목소리가 묻고 남자 목소리가 답한다)")
    if any(a and b for a, b in zip(q, q[1:])): bad.append("질문이 잇달아 두 번 나옴")
    n = sum(len(re.sub(r"\s", "", s)) for x in ep["scenes"] for s in x["say"])
    if not 170 <= n <= 260: bad.append(f"분량 {n}자 (170~260자여야 함)")
    w = F.get("우승", {}).get("이름")
    if w and any(re.search(re.escape(w) + r".{0,6}(우승|통일|이겼|다 가졌)", " ".join(x["say"])) for x in ep["scenes"][:-2]): bad.append("결말이 너무 일찍 나옴")
    return bad


def learned() -> tuple[str, str]:
    """주간 리포트가 남긴 '배운 점'(data/tune.json). 규칙 아래에 덧붙일 글과 그 주. 없으면 빈 글."""
    from . import weekly
    t = weekly.tune(); ls = t["lessons"]
    return ("\n\n[지난 성과에서 배운 점. 참고만 하고, 위 규칙이나 계산 결과와 부딪치면 규칙과 계산이 먼저다]\n" + "\n".join(f"- {x}" for x in ls), t["week"]) if ls else ("", "")


def write(eid: str, spec: dict) -> dict:
    """spec = {sim, seed|start}"""
    studio(); from aimoney import editor, music
    g = sims.load(); F = facts.KINDS[spec["sim"]](g, spec); names = [c["name"] for c in g["sgg"]]; old = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(EP.glob("*.json"))][-6:]; note = ""; more, wk = learned()
    seen = "\n".join(f"- {o['title']} / 첫 문장: {o['scenes'][0]['say'][0]}" for o in old)
    for _ in range(6):
        r = editor.ask(f"{RULES}{more}\n\n[지난 편. 첫 문장과 전개를 되풀이하지 않는다]\n{seen}\n\n[계산 결과]\n{json.dumps(F, ensure_ascii=False)}\n{note}", SCHEMA, "opus")
        ep = {"id": eid, **spec, **({"tune": wk} if wk else {}), "from": 0, "music": music.pick(MOOD[spec["sim"]], past=[o["music"] for o in old]), **{k: r[k] for k in ("title", "title_lines", "description", "comment")}, "scenes": [{"say": x["say"], "to": x["to"], "by": min(1, max(.02, x["by"])), "cam": {"at": x["at"], "z": min(6, max(1.12, x["zoom"]))}, "hl": x["hl"], "hold": min(2, max(0, x["hold"])), **({"big": x["big"], "sfx": "ding"} if x.get("big") else {})} for x in r["scenes"]]}
        bad = check(ep, F, names)
        if not bad:                                                             # 말과 화면 대조: 숫자판·탈락 여부·닿는 날, 그리고 말하는 동네가 화면 안에 있는지
            from . import match
            e, n = match.check(ep, g); bad = e + [x + " → 그 장면의 카메라를 그 동네나 전국으로 바꾸거나, 화면에 있는 곳만 말한다" for x in n]
        if not bad:
            v = editor.ask(f"{VERIFY}\n[계산 결과]\n{json.dumps(F, ensure_ascii=False)}\n[대본]\n{json.dumps(ep, ensure_ascii=False)}", {"type": "object", "additionalProperties": False, "required": ["errors"], "properties": {"errors": {"type": "array", "items": S}}}, "sonnet")
            bad = v["errors"]
        if not bad:
            (EP / f"{eid}.json").write_text(json.dumps(ep, ensure_ascii=False, indent=1), encoding="utf-8"); return ep
        log("대본 다시: " + " / ".join(bad)[:400]); note = "\n[직전 대본]\n" + json.dumps(r, ensure_ascii=False) + "\n[직전 대본의 잘못. 이것만 고치고, 잘못이 없는 장면은 그대로 둔다]\n" + "\n".join(bad)          # 직전 대본을 같이 줘야 고친 것이 다시 틀어지지 않는다
    raise Stop("대본이 검사를 통과하지 못했어요: " + " / ".join(bad)[:300])
