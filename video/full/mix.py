"""Lay the narration over each rendered chapter at the cue times written by full.py, then join the chapters.

manim's own sound mixing dropped and shifted clips, so the scenes record when each line starts
(cues/<Scene>.json) and this script builds the voice track with ffmpeg. Usage: python mix.py
"""
import json
import pathlib
import subprocess

HERE = pathlib.Path(__file__).parent
SCENES = ["C01_Intro", "C02_Tie", "C03_Strategies", "C04_Moment", "C05_Correction", "C06_Family", "C07_UseCase",
          "C07b_UseCaseFields", "C08_Errors", "C09_Convergence", "C10_Nastran"]
OUT = HERE / "mixed"
OUT.mkdir(exist_ok=True)

for s in SCENES:
    video = HERE / "media" / s / "videos" / "full" / "1080p30" / f"{s}.mp4"
    cues = [c for c in json.load(open(HERE / "cues" / f"{s}.json"))[s] if c[0] != "END"]
    end = json.load(open(HERE / "cues" / f"{s}.json"))[s][-1][1]
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(video)]
    for name, _ in cues:
        cmd += ["-i", str(HERE / "audio" / f"{name}.wav")]
    parts = [f"[{k + 1}:a]aresample=48000,adelay={int(t * 1000)}:all=1[a{k}]" for k, (_, t) in enumerate(cues)]
    mix = "".join(f"[a{k}]" for k in range(len(cues)))
    graph = ";".join(parts) + f";{mix}amix=inputs={len(cues)}:normalize=0,apad,atrim=0:{end}[aout]"
    cmd += ["-filter_complex", graph, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
            str(OUT / f"{s}.mp4")]
    subprocess.run(cmd, check=True)
    print(s, len(cues), "lines", end, "s", flush=True)

(OUT / "list.txt").write_text("".join(f"file '{s}.mp4'\n" for s in SCENES))
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(OUT / "list.txt"),
                "-c:v", "libx264", "-crf", "22", "-preset", "medium", "-c:a", "aac", "-b:a", "160k",
                "-movflags", "+faststart", str(HERE / "ncmproj_full.mp4")], check=True)
print("done")
