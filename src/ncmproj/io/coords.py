"""Coordinate systems CORD2R / CORD2C / CORD2S (nested references resolved)."""
import numpy as np


# --------------------------------------------------------------------------
# coordinate systems
# --------------------------------------------------------------------------
class CoordinateSystem:
    def __init__(self, kind, rid, A, B, C):
        self.kind, self.rid, self.abc = kind, rid, (np.array(A), np.array(B), np.array(C))
        self.resolved = False

    def resolve(self, cords):
        if self.resolved:
            return
        A, B, C = self.abc
        if self.rid:
            ref = cords[self.rid]; ref.resolve(cords)
            A, B, C = ref.to_basic(A), ref.to_basic(B), ref.to_basic(C)
        ez = (B - A) / np.linalg.norm(B - A)
        ex = (C - A) - np.dot(C - A, ez) * ez; ex /= np.linalg.norm(ex)
        self.origin, self.R = A, np.c_[ex, np.cross(ez, ex), ez]
        self.resolved = True

    def to_basic(self, x):
        x = np.asarray(x, float)
        if self.kind == "C":
            r, th, z = x; th = np.radians(th); x = np.array([r * np.cos(th), r * np.sin(th), z])
        elif self.kind == "S":
            r, th, ph = x; th, ph = np.radians(th), np.radians(ph)
            x = np.array([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)])
        return self.origin + self.R @ x

