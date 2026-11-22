"""Conservation metrics for load transfer."""
import numpy as np


def resultant(forces):
    """Total force vector (3,)."""
    return np.asarray(forces, float).sum(axis=0)


def moment_about(points, forces, ref=(0.0, 0.0, 0.0), moments=None):
    """Total moment of point forces (and optional nodal moments) about ``ref``."""
    r = np.asarray(points, float) - np.asarray(ref, float)
    m = np.cross(r, np.asarray(forces, float)).sum(axis=0)
    if moments is not None:
        m = m + np.asarray(moments, float).sum(axis=0)
    return m


def transfer_report(src_pts, src_f, tgt_pts, tgt_f, ref=None):
    """Absolute/relative force and moment errors of a transfer."""
    if ref is None:
        ref = np.asarray(src_pts, float).mean(axis=0)
    Fs, Ft = resultant(src_f), resultant(tgt_f)
    Ms, Mt = moment_about(src_pts, src_f, ref), moment_about(tgt_pts, tgt_f, ref)
    nF, nM = np.linalg.norm(Fs), np.linalg.norm(Ms)
    return {
        "force_error": float(np.linalg.norm(Ft - Fs)),
        "moment_error": float(np.linalg.norm(Mt - Ms)),
        "force_rel_error": float(np.linalg.norm(Ft - Fs) / nF) if nF > 0 else 0.0,
        "moment_rel_error": float(np.linalg.norm(Mt - Ms) / nM) if nM > 0 else 0.0,
    }
