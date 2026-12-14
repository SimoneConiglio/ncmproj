# Presentations

- `ncmproj_nastran_optistruct.pptx`: interfacing with MSC Nastran and OptiStruct while
  keeping control of the equations (12 slides, speaker notes). Glued contact (`BCONECT`)
  and `TIE` cards become explicit `MPC*` cards whose header names the strategy, each
  equation is a row of the operator, and `examples/audit_mpc.py` re-checks resultant and
  moment from the deck alone. Slide 3 embeds the video `video/deck_to_mpc.mp4`.

The deck predates the convergence study of version 0.7.0: it recommends WACA and RL-RBF
with the rigid correction without the reservation that their local interface stresses do
not converge under refinement (see the theory page, *Convergence*). Where local stresses
matter, use the mortar method or INTERNODES (Python only).
