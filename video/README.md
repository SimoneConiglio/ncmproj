# Explainer video

A 4.3-minute explainer in the 3Blue1Brown style (`ncmproj_explainer.mp4`, 1080p60), made with
[manim](https://www.manim.community/) and narrated with [Kokoro](https://github.com/hexgrad/kokoro)
(ONNX build, voice `am_michael`).

To rebuild it:

```bash
pip install manim kokoro-onnx soundfile        # also needs LaTeX, dvisvgm and ffmpeg
# model files: kokoro-v1.0.onnx and voices-v1.0.bin from
# https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0
python tts.py /path/to/model_dir               # writes audio/*.wav and durations.json
manim -qh explainer.py Explainer
```

- `narration.py` holds the voice-over script, one line per beat. Edit the text there.
- `explainer.py` times each animation to the length of its audio clip, so re-running
  `tts.py` and then manim keeps picture and sound in sync.
- The bar chart uses the configuration (1) bending-traction medians in `results/`.

## From a contact card to auditable equations

`deck_to_mpc.mp4` (29 s, 1080p60, no narration) shows how a `BCONECT` or `TIE` card becomes
the operator Π, one row of Π one `MPC*` equation, and how each equation is re-checked for
resultant and moment. It is embedded in `presentation/ncmproj_nastran_optistruct.pptx`.

```bash
manim -qh deck_to_mpc.py DeckToMPC
```
