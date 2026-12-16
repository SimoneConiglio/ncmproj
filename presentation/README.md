# Presentations

- `ncmproj_nastran_optistruct.pptx`: interfacing with MSC Nastran and OptiStruct while
  keeping control of the equations (28 slides that follow the ten chapters of the narrated video `video/full/ncmproj_full.mp4`, speaker notes, and an appendix). Glued contact (`BCONECT`)
  and `TIE` cards become explicit `MPC*` cards whose header names the strategy, each
  equation is a row of the operator, and `examples/audit_mpc.py` re-checks resultant and
  moment from the deck alone. The animations are GIFs cut from the video: `gifs/`, made by `python make_gifs.py` after `video/full/build.sh` (it reads the scene renders and the cue times).

The recommended operator is the mortar method (with the rigid correction on curved
interfaces): slide 10 shows, from the convergence study of version 0.7.0, that its interface
stresses converge under refinement while those of WACA and RBF with the rigid correction stay
at 20-26 %. WACA and RBF are kept for studies that need only the global stiffness.

The appendix carries the results of the first presentation: the four manim animations
(moment transfer, rows and columns, the obstruction on curved faces, local patterns), the
benchmark of the 2018 paper with its error maps, the 3D stress, error and displacement
fields, the patch-test tables, and the formulas of each correction (A1-A8).
