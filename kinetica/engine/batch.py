"""The arm's dynamics for many arms at once, in plain numpy, for the strike planner.

Same bodies, joints and rotor inertias as the MuJoCo model, written out for this one kind of arm: three shoulder joints about one
point and the elbow. Each body is ten numbers, from the parameters and not from MuJoCo's principal axes: its mass, its first
moment and its inertia tensor about its own joint, so a centre of mass may lie anywhere. Checked against MuJoCo.
Arrays are (n,) per component. Contacts with the post and base are not in here. Frame and joint order
as everywhere: x right, y forward, z up; pitch, abduction, rotation, elbow.
"""
from __future__ import annotations

import numpy as np

from ..physics.model import ARM_BODIES, ArmModel


def about_joint(b: dict) -> list[float]:
    """Mass, first moment (3) and tensor about the joint (xx yy zz xy xz yz) of a body given by its centre of mass."""
    m, c = float(b["mass"]), np.asarray(b["com"], dtype=float)
    J = np.asarray(b["inertia"], dtype=float) + m * (c @ c * np.eye(3) - np.outer(c, c))
    return [m, *(float(v) for v in m * c), *(float(J[i, j]) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)))]


def _times(b, v0, v1, v2):
    """The body's tensor times a vector."""
    return b[4] * v0 + b[7] * v1 + b[8] * v2, b[7] * v0 + b[5] * v1 + b[9] * v2, b[8] * v0 + b[9] * v1 + b[6] * v2


def _moment(b, o, al, a):
    """Moment about the joint for angular speed o, angular acceleration al and the joint's own acceleration a (gravity in it)."""
    L, K = _times(b, *o), _times(b, *al)
    return (K[0] + o[1] * L[2] - o[2] * L[1] + b[2] * a[2] - b[3] * a[1], K[1] + o[2] * L[0] - o[0] * L[2] + b[3] * a[0] - b[1] * a[2],
            K[2] + o[0] * L[1] - o[1] * L[0] + b[1] * a[1] - b[2] * a[0])


class BatchArm:
    def __init__(self, arm: ArmModel):
        m, p = arm.mj, arm.params
        self.l1 = float(p["geometry.upper_arm_length"])
        self.l2 = float(p["geometry.forearm_length"])
        self.g = float(p["sim.gravity"])
        self.rotor = [float(m.dof_armature[a]) for a in arm.dof_adr]
        self.body = [about_joint(arm.bodies[b]) for b in ARM_BODIES]        # A, B, U and F below

    def dynamics(self, q, w):
        """q, w: 4 arrays each. Returns the mass matrix (10 arrays, lower triangle by rows), the bias torque
        (4), the fist position (3), and the fist Jacobian as 4 columns of 3 (world axes)."""
        p, a, r, e = q
        wp, wa, wr, we = w
        cp, sp, ca, sa, cr, sr, ce, se = np.cos(p), np.sin(p), np.cos(a), np.sin(a), np.cos(r), np.sin(r), np.cos(e), np.sin(e)
        l1, l2, g = self.l1, self.l2, self.g
        A, B, U, F = self.body
        # Joint axes in the frames of bracket B, the upper arm U and the forearm F. In B: pitch (ca, 0, -sa), abduction (0, -1, 0).
        # In U: pitch pu, abduction (au0, au1, 0), rotation (0, 0, 1). In F: pitch (pu0, pf1, pf2), abduction (au0, af1, af2),
        # rotation (0, se, ce), elbow (1, 0, 0)
        pu0, pu1, pu2 = ca * cr, -ca * sr, -sa
        au0, au1 = -sr, -cr
        pf1, pf2 = ce * pu1 + se * pu2, -se * pu1 + ce * pu2
        af1, af2 = ce * au1, -se * au1
        # angular speed in B, U and F, and angular acceleration with every joint acceleration zero
        ob0, ob1, ob2 = wp * ca, -wa, -wp * sa
        ou0, ou1, ou2 = wp * pu0 + wa * au0, wp * pu1 + wa * au1, wp * pu2 + wr
        of0, of1, of2 = ou0 + we, ce * ou1 + se * ou2, -se * ou1 + ce * ou2
        ab0, ab2 = ob2 * wa, -ob0 * wa
        al0, al1, al2 = cr * ab0 + ou1 * wr, -sr * ab0 - ou0 * wr, ab2
        aF0, aF1, aF2 = al0, ce * al1 + se * al2 + of2 * we, -se * al1 + ce * al2 - of1 * we
        # gravity as an upward acceleration of the base
        ub0, ub1, ub2 = g * sa * cp, g * sp, g * ca * cp
        uu0, uu1, uu2 = cr * ub0 + sr * ub1, -sr * ub0 + cr * ub1, ub2
        # the two brackets
        zero = 0.0
        nB = _moment(B, (ob0, ob1, ob2), (ab0, zero, ab2), (ub0, ub1, ub2))
        m00 = A[4] + B[4] * ca * ca + B[6] * sa * sa - 2.0 * B[8] * ca * sa
        m10 = B[9] * sa - B[7] * ca
        h0 = g * (A[2] * cp - A[3] * sp) + ca * nB[0] - sa * nB[2]
        # the upper arm
        P, Q = _times(U, pu0, pu1, pu2), _times(U, au0, au1, zero)
        nU = _moment(U, (ou0, ou1, ou2), (al0, al1, al2), (uu0, uu1, uu2))
        m00 = m00 + pu0 * P[0] + pu1 * P[1] + pu2 * P[2]
        m10 = m10 + au0 * P[0] + au1 * P[1]
        m11 = B[5] + au0 * Q[0] + au1 * Q[1]
        h0 = h0 + pu0 * nU[0] + pu1 * nU[1] + pu2 * nU[2]
        h1 = -nB[1] + au0 * nU[0] + au1 * nU[1]
        m20, m21, m22, h2 = P[2], Q[2], U[6], nU[2]
        # the forearm, about the elbow, and the elbow's own motion: vP and vA are its speed per unit of pitch and abduction
        m, s0, s1, s2 = F[:4]
        vP0, vP1, vP2 = -l1 * pu1, ce * l1 * pu0, -se * l1 * pu0
        vA0, vA1, vA2 = -l1 * au1, ce * l1 * au0, -se * l1 * au0
        P, Q, R = _times(F, pu0, pf1, pf2), _times(F, au0, af1, af2), _times(F, zero, se, ce)
        xP0, xP1, xP2 = pf1 * s2 - pf2 * s1, pf2 * s0 - pu0 * s2, pu0 * s1 - pf1 * s0                 # joint axis x first moment
        xA0, xA1, xA2 = af1 * s2 - af2 * s1, af2 * s0 - au0 * s2, au0 * s1 - af1 * s0
        xR0, xR1, xR2 = se * s2 - ce * s1, ce * s0, -se * s0
        m00 = m00 + pu0 * P[0] + pf1 * P[1] + pf2 * P[2] + m * (vP0 * vP0 + vP1 * vP1 + vP2 * vP2) + 2.0 * (xP0 * vP0 + xP1 * vP1 + xP2 * vP2) + self.rotor[0]
        m10 = (m10 + au0 * P[0] + af1 * P[1] + af2 * P[2] + m * (vA0 * vP0 + vA1 * vP1 + vA2 * vP2)
               + xA0 * vP0 + xA1 * vP1 + xA2 * vP2 + vA0 * xP0 + vA1 * xP1 + vA2 * xP2)
        m11 = m11 + au0 * Q[0] + af1 * Q[1] + af2 * Q[2] + m * (vA0 * vA0 + vA1 * vA1 + vA2 * vA2) + 2.0 * (xA0 * vA0 + xA1 * vA1 + xA2 * vA2) + self.rotor[1]
        m20 = m20 + se * P[1] + ce * P[2] + xR0 * vP0 + xR1 * vP1 + xR2 * vP2
        m21 = m21 + se * Q[1] + ce * Q[2] + xR0 * vA0 + xR1 * vA1 + xR2 * vA2
        m22 = m22 + se * R[1] + ce * R[2] + self.rotor[2]
        m30, m31, m32 = P[0] - s2 * vP1 + s1 * vP2, Q[0] - s2 * vA1 + s1 * vA2, R[0]
        m33 = np.full_like(p, F[4] + self.rotor[3])
        e0, e1, e2 = uu0 - l1 * (al1 + ou0 * ou2), uu1 + l1 * (al0 - ou1 * ou2), uu2 + l1 * (ou0 * ou0 + ou1 * ou1)     # of the elbow, in U
        f0, f1, f2 = e0, ce * e1 + se * e2, -se * e1 + ce * e2
        nF = _moment(F, (of0, of1, of2), (aF0, aF1, aF2), (f0, f1, f2))
        t0, t1, t2 = of1 * s2 - of2 * s1, of2 * s0 - of0 * s2, of0 * s1 - of1 * s0
        g0 = m * f0 + aF1 * s2 - aF2 * s1 + of1 * t2 - of2 * t1
        g1 = m * f1 + aF2 * s0 - aF0 * s2 + of2 * t0 - of0 * t2
        g2 = m * f2 + aF0 * s1 - aF1 * s0 + of0 * t1 - of1 * t0
        h0 = h0 + pu0 * nF[0] + pf1 * nF[1] + pf2 * nF[2] + vP0 * g0 + vP1 * g1 + vP2 * g2
        h1 = h1 + au0 * nF[0] + af1 * nF[1] + af2 * nF[2] + vA0 * g0 + vA1 * g1 + vA2 * g2
        h2 = h2 + se * nF[1] + ce * nF[2]
        h3 = nF[0]
        # fist in U: (0,0,-l1) + Rx(e)(0,0,-l2) = (0, l2 se, -l1 - l2 ce); columns = axis x r in U, then to world
        ry, rz = l2 * se, -l1 - l2 * ce
        cols = ((pu1 * rz - pu2 * ry, -pu0 * rz, pu0 * ry), (au1 * rz, -au0 * rz, au0 * ry), (-ry, zero, zero),
                (zero, l2 * ce, l2 * se))

        def world(v):
            b0, b1, b2 = cr * v[0] - sr * v[1], sr * v[0] + cr * v[1], v[2]
            c0, c2 = ca * b0 - sa * b2, sa * b0 + ca * b2
            return c0, cp * b1 - sp * c2, sp * b1 + cp * c2
        return ((m00, m10, m11, m20, m21, m22, m30, m31, m32, m33), (h0, h1, h2, h3), world((zero, ry, rz)),
                [world(c) for c in cols])


def factor(M):
    """L D L^T of the 4 x 4 mass matrices."""
    m00, m10, m11, m20, m21, m22, m30, m31, m32, m33 = M
    i0 = 1.0 / m00
    a, b, c = m10 * i0, m20 * i0, m30 * i0
    i1 = 1.0 / (m11 - a * m10)
    s, t = m21 - b * m10, m31 - c * m10
    d, e = s * i1, t * i1
    i2 = 1.0 / (m22 - b * m20 - d * s)
    u = m32 - c * m20 - e * s
    f = u * i2
    i3 = 1.0 / (m33 - c * m30 - e * t - f * u)
    return a, b, c, d, e, f, i0, i1, i2, i3


def solve(F, y):
    a, b, c, d, e, f, i0, i1, i2, i3 = F
    y0 = y[0]
    y1 = y[1] - a * y0
    y2 = y[2] - b * y0 - d * y1
    x3 = (y[3] - c * y0 - e * y1 - f * y2) * i3
    x2 = y2 * i2 - f * x3
    x1 = y1 * i1 - d * x2 - e * x3
    return y0 * i0 - a * x1 - b * x2 - c * x3, x1, x2, x3
