"""음질 점수 작업자 (.venv-mos 파이썬). 표준입력으로 wav 경로를 한 줄씩 받아 NISQA 점수(1~5, 사람이 매긴 음질 점수를 흉내 낸 모델)를 한 줄씩 돌려준다.
조각나거나 지직거리는 소리를 걸러 내는 데만 쓴다: 말투가 자연스러운지는 재지 못한다 (기계가 읽은 견본도 5점이 나온다)."""
import sys, warnings
warnings.filterwarnings("ignore")
import librosa, torch
from torchmetrics.functional.audio.nisqa import non_intrusive_speech_quality_assessment as nisqa
print("ready", flush=True)
for line in sys.stdin:
    try:
        a, _ = librosa.load(line.strip(), sr=16000, mono=True); print(f"{float(nisqa(torch.tensor(a), 16000)[0]):.3f}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"nan {type(e).__name__}", flush=True)
