"""공통: 경로, 외장 디스크 점검, 알림. 음성·믹싱·업로드의 검증된 부품은 ~/aimoney 것을 읽기만 해서 쓴다."""
from __future__ import annotations

import json, os, shutil, sys, tomllib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path.home(); FILMCRAFT, AIMONEY = HOME / "filmcraft", HOME / "aimoney"
# 무거운 것(지형·모델·음성·중간 파일·완성본)을 두는 곳. 2026-12-30 사용자 요청으로 외장 SSD(/Volumes/ExtSSD) → 외장 하드(Archive, WD 4TB APFS)로 옮겼다. 변수 이름 SSD 는 그대로 둔다(여러 파일이 쓴다)
SSD = Path(os.environ.get("MAPSIM_SSD") or "/Volumes/Archive/mapsim")
DATA, LOGS, SECRETS = ROOT / "data", ROOT / "logs", ROOT / "secrets"
FFMPEG = AIMONEY / "tools" / "ffmpeg"


class Stop(RuntimeError):
    """만들지 않고 안전하게 멈춰야 하는 이유."""


def need_ssd() -> None:
    if not SSD.parent.is_mount(): raise Stop(f"외장 하드({SSD.parent.name})가 연결돼 있지 않아요. 하드 독의 전원과 케이블을 확인해 주세요")   # 내장 디스크에 같은 이름 폴더가 생기는 사고 방지
    if shutil.disk_usage(SSD.parent).free < 10e9: raise Stop(f"외장 하드({SSD.parent.name}) 공간이 10GB 보다 적어요")


def log(m: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)
