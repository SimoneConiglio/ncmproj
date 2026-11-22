"""Synthesize narration with Kokoro (ONNX). Usage: python tts.py MODEL_DIR"""
import json, sys, pathlib
import soundfile as sf
from kokoro_onnx import Kokoro
from narration import LINES

mdir = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "../../kokoro")
out = pathlib.Path(__file__).parent / "audio"; out.mkdir(exist_ok=True)
k = Kokoro(str(mdir / "kokoro-v1.0.onnx"), str(mdir / "voices-v1.0.bin"))
dur = {}
for key, text in LINES.items():
    s, sr = k.create(text, voice="am_michael", speed=1.0, lang="en-us")
    sf.write(out / f"{key}.wav", s, sr)
    dur[key] = len(s) / sr
    print(f"{key:6s} {dur[key]:5.1f}s")
json.dump(dur, open(out / "durations.json", "w"), indent=1)
print("total", sum(dur.values()))
