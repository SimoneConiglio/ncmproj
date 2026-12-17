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

## Full narrated video (23.4 minutes)

`full/ncmproj_full.mp4` (1080p30, narrated with Kokoro, voice `am_michael`) explains the whole
work in ten chapters: the problem, the tie operator Π (rows and columns), the strategies
(projection, RL-RBF, mortar, WACA, INTERNODES), the lost moment, the rigid correction, the
family of corrections and the obstruction on curved faces, the 3D test case of the 2018 paper
(manim 3D scene and the rendered stress, error and displacement fields), the three error
measures and the patch tests, the convergence study, and the MPC route to MSC Nastran and
OptiStruct (with the nastran_sv check).

```bash
cd full
python tts_full.py /path/to/model_dir   # narration_full.py → audio/*.wav and durations.json
./build.sh                              # renders the 11 scenes of full.py and joins them
```
