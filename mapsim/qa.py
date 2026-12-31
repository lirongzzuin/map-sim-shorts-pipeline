"""완성본 검수: 규격, 길이, 음량, 검은 화면·멈춤, 말이 대본과 같은지."""
from __future__ import annotations

import json, re, subprocess
from pathlib import Path

from .core import FFMPEG, ROOT, SSD
from .make import studio


def check(eid: str, light=False) -> list[str]:
    """light: 음성 받아쓰기(무거움)를 빼고 파일만 본다. 만들 때 이미 받아쓰기까지 통과한 영상을 올리기 직전에 쓴다."""
    f = SSD / "out" / eid / "short.mp4"; bad = []
    r = subprocess.run([str(FFMPEG), "-hide_banner", "-i", str(f), "-vf", "blackdetect=d=0.2,freezedetect=n=-55dB:d=2", "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True, timeout=300).stderr
    if "1080x1920" not in r: bad.append("화면 크기가 1080x1920 이 아님")
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r).groups(); d = int(h) * 3600 + int(m) * 60 + float(s)
    if not 20 <= d <= 58: bad.append(f"길이 {d:.0f}초")
    i = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", r)[-1]); p = float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r)[-1])
    if not -15.5 <= i <= -12.5: bad.append(f"음량 {i} LUFS")
    if p > -.5: bad.append(f"피크 {p} dB")
    if "black_start" in r: bad.append("검은 화면 있음")
    if "freeze_start" in r: bad.append("2초 넘게 멈춘 화면 있음")
    v = 0. if light else studio()[0].voice_check(json.loads((SSD / "work" / eid / "timeline.json").read_text()))
    if v > .15: bad.append(f"음성이 대본과 {v:.0%} 다름")
    if not light:                                                            # 수는 문장마다 따로 듣는다: 전체 차이 비율로는 318 을 308 로 읽어도 통과한다 (2026-12-30)
        from .make import heard_numbers
        bad += ["숫자를 다르게 읽음: " + b for b in heard_numbers(json.loads((SSD / "work" / eid / "timeline.json").read_text()))]
    from . import match
    ep = json.loads((ROOT / "episodes" / f"{eid}.json").read_text(encoding="utf-8")); bad += ["말과 화면: " + b for b in match.check(ep)[0]]
    print(f"{eid}: {d:.1f}초, {i} LUFS, 피크 {p} dB, 음성 차이 {v:.0%}", "→", bad or "통과"); return bad
