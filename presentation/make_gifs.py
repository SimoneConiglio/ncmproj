"""Cut the animated GIFs of the presentation from the rendered chapters of the full video.

Each GIF starts at a narration cue of video/full (cues/<Scene>.json, written when the scenes render)
plus an offset, so the clips follow the video when it is re-rendered. Usage: python make_gifs.py
"""
import json
import pathlib
import subprocess

VIDEO = pathlib.Path(__file__).parent.parent / "video" / "full"
OUT = pathlib.Path(__file__).parent / "gifs"
OUT.mkdir(exist_ok=True)
WIDTH, FPS = 720, 10

# name: (scene, cue, offset after the cue [s], length [s])
CLIPS = {
    "meshes": ("C01_Intro", "b", 0.0, 9),
    "rows_columns": ("C02_Tie", "e", 0.0, 12),
    "projection": ("C03_Strategies", "p2", 0.0, 11),
    "projection_rows": ("C03_Strategies", "p3", 0.5, 11),
    "rbf": ("C03_Strategies", "r2", 0.0, 14),
    "mortar": ("C03_Strategies", "m3b", 0.0, 24),
    "waca": ("C03_Strategies", "w2", 0.0, 11),
    "internodes": ("C03_Strategies", "i2", 0.0, 14),
    "moment": ("C04_Moment", "b", 0.0, 12),
    "closest_row": ("C05_Correction", "c", 0.0, 7),
    "corrected_arc": ("C05_Correction", "f", 0.0, 10),
    "obstruction": ("C06_Family", "f", 0.0, 9),
    "local_pattern": ("C06_Family", "h", 0.0, 9),
    "bricks": ("C07_UseCase", "a", 0.5, 16),
    "boundary": ("C07_UseCase", "d", 0.0, 13),
    "layer_error": ("C08_Errors", "e", 0.0, 10),
    "levels": ("C09_Convergence", "a", 0.0, 10),
    "stress_curves": ("C09_Convergence", "d", 0.0, 10),
    "deck_to_mpc": ("C10_Nastran", "c", 0.0, 9),
}

for name, (scene, cue, off, length) in CLIPS.items():
    cues = dict(json.load(open(VIDEO / "cues" / f"{scene}.json"))[scene])
    t0 = cues[f"{scene}_{cue}"] + off
    src = VIDEO / "media" / scene / "videos" / "full" / "1080p30" / f"{scene}.mp4"
    # The clip opens on its last frame, held 1.5 s, so a still view of the slide (a PDF export, the
    # editor before playback) shows the finished picture rather than an empty fade-in.
    vf = (f"fps={FPS},scale={WIDTH}:-1:flags=lanczos,split[m][c];[c]reverse,trim=end_frame=1,"
          f"loop={int(1.5 * FPS)}:1:0,setpts=N/{FPS}/TB[h];[h][m]concat=n=2:v=1,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
          f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t0:.2f}", "-t", str(length), "-i", str(src),
                    "-vf", vf, "-loop", "0", str(OUT / f"{name}.gif")], check=True)
    print(f"{name:16s} {(OUT / f'{name}.gif').stat().st_size / 1e6:5.2f} MB", flush=True)
