"""Synthesize the narration of the full video with Kokoro (ONNX). Usage: python tts_full.py MODEL_DIR"""
import json, pathlib, sys
import soundfile as sf
from kokoro_onnx import Kokoro
from narration_full import CHAPTERS

mdir = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "../../../kokoro")
out = pathlib.Path(__file__).parent / "audio"; out.mkdir(exist_ok=True)
k = Kokoro(str(mdir / "kokoro-v1.0.onnx"), str(mdir / "voices-v1.0.bin"))
dur = json.load(open(out / "durations.json")) if (out / "durations.json").exists() else {}
ONLY = sys.argv[2:]
for ch, beats in CHAPTERS.items():
    if ONLY and ch not in ONLY:
        continue
    for key, text in beats.items():
        name = f"{ch}_{key}"
        s, sr = k.create(text, voice="am_michael", speed=0.92, lang="en-us")
        sf.write(out / f"{name}.wav", s, sr)
        dur[name] = len(s) / sr
    json.dump(dur, open(out / "durations.json", "w"), indent=1)
    print(ch, round(sum(v for n, v in dur.items() if n.startswith(ch)), 1), flush=True)
print("total min", sum(dur.values()) / 60)
