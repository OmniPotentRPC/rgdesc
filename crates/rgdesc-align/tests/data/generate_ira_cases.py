#!/usr/bin/env python3
"""Generate the recorded libira cases in ira_reference.txt.

The default seed rewrites the published file. CONVENTION.md states the
application rule and the line format.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from ctypes import CDLL, POINTER, c_char, c_double, c_int, pointer

KMAX = 1.8
PUBLIC_SEED = 0xA61A6C31
DEFAULT_LIB = os.environ.get("IRA_LIB", "")


def dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(R, v):
    return (
        R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
        R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
        R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
    )


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def transpose(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def det3(R):
    a, b, c = R
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def eye():
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def orth_err(R):
    G = matmul(transpose(R), R)
    err = 0.0
    for i in range(3):
        for j in range(3):
            target = 1.0 if i == j else 0.0
            err = max(err, abs(G[i][j] - target))
    return err


def num(x):
    s = format(float(x), ".17g")
    if float(s) != float(x):
        s = float(x).hex()
    return s


def toks(vals):
    return " ".join(num(v) for v in vals)


def flat_xyz(pts):
    out = []
    for p in pts:
        out.extend(p)
    return out


def rod(axis, ang):
    n = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
    ax, ay, az = axis[0] / n, axis[1] / n, axis[2] / n
    c, s = math.cos(ang), math.sin(ang)
    C = 1.0 - c
    return [
        [c + ax * ax * C, ax * ay * C - az * s, ax * az * C + ay * s],
        [ay * ax * C + az * s, c + ay * ay * C, ay * az * C - ax * s],
        [az * ax * C - ay * s, az * ay * C + ax * s, c + az * az * C],
    ]


def random_rotation(rng, mirror):
    axis = (rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0))
    if axis[0] == 0.0 and axis[1] == 0.0 and axis[2] == 0.0:
        axis = (1.0, 0.0, 0.0)
    ang = rng.uniform(0.15, 2.0 * math.pi - 0.15)
    R = rod(axis, ang)
    if mirror:
        S = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
        R = matmul(S, R)
    return R


def random_translation(rng):
    v = (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))
    n = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) or 1.0
    length = rng.uniform(0.3, 5.0)
    return (length * v[0] / n, length * v[1] / n, length * v[2] / n)


def centroid(pts):
    n = len(pts)
    return (
        sum(p[0] for p in pts) / n,
        sum(p[1] for p in pts) / n,
        sum(p[2] for p in pts) / n,
    )


def balanced_species(n, nspec, rng):
    sp = [(i % nspec) + 1 for i in range(n)]
    rng.shuffle(sp)
    return sp


def random_cloud(rng, n, nspec):
    scale = 1.45 * (n ** (1.0 / 3.0))
    pts = []
    guard = 0
    limit = 4000 * n
    while len(pts) < n and guard < limit:
        guard += 1
        x, y, z = rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)
        if x * x + y * y + z * z > 1.0:
            continue
        p = (x * scale, y * scale, z * scale)
        if all(dist(p, q) >= 0.9 for q in pts):
            pts.append(p)
    if len(pts) < n:
        side = int(math.ceil(n ** (1.0 / 3.0))) + 1
        pool = []
        for ix in range(side):
            for iy in range(side):
                for iz in range(side):
                    j = (
                        rng.uniform(-0.12, 0.12),
                        rng.uniform(-0.12, 0.12),
                        rng.uniform(-0.12, 0.12),
                    )
                    pool.append((ix * 1.7 + j[0], iy * 1.7 + j[1], iz * 1.7 + j[2]))
        rng.shuffle(pool)
        pts = pool[:n]
    return pts, balanced_species(n, nspec, rng)


def grow(pts, k, rng):
    n = len(pts)
    seed = rng.randrange(n)
    chosen = [seed]
    used = {seed}
    while len(chosen) < k:
        best = None
        bestd = None
        for i in range(n):
            if i in used:
                continue
            d = min(dist(pts[i], pts[j]) for j in chosen)
            if best is None or d < bestd or (d == bestd and i < best):
                best = i
                bestd = d
        chosen.append(best)
        used.add(best)
    return chosen


def polygon(n, radius):
    return [
        (radius * math.cos(2.0 * math.pi * k / n), radius * math.sin(2.0 * math.pi * k / n), 0.0)
        for k in range(n)
    ]


def icosahedron():
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    pts = []
    for i in range(3):
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                p = [0.0, 0.0, 0.0]
                p[i] = s1
                p[(i + 1) % 3] = s2 * phi
                pts.append(tuple(p))
    return pts


def shape_shell(name):
    if name == "octahedron":
        pts = [
            (1.5, 0.0, 0.0), (-1.5, 0.0, 0.0),
            (0.0, 1.5, 0.0), (0.0, -1.5, 0.0),
            (0.0, 0.0, 1.5), (0.0, 0.0, -1.5),
        ]
        return pts, [1] * len(pts)
    if name == "cube":
        pts = [(x, y, z) for x in (-1.2, 1.2) for y in (-1.2, 1.2) for z in (-1.2, 1.2)]
        return pts, [1] * len(pts)
    if name == "icosahedron":
        pts = [(1.2 * c for c in p) for p in icosahedron()]
        return [tuple(p) for p in pts], [1] * 12
    if name == "tetrahedron":
        raw = [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)]
        pts = []
        for p in raw:
            nrm = math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2)
            pts.append(tuple(1.4 * c / nrm for c in p))
        return pts, [1] * 4
    if name == "bipyramid":
        pts = []
        for k in range(3):
            a = 2.0 * math.pi * k / 3.0
            pts.append((1.3 * math.cos(a), 1.3 * math.sin(a), 0.0))
        pts.append((0.0, 0.0, 1.5))
        pts.append((0.0, 0.0, -1.5))
        return pts, [1] * 5
    if name == "nacl":
        pts = []
        sp = []
        for x in (-1.3, 1.3):
            for y in (-1.3, 1.3):
                for z in (-1.3, 1.3):
                    pts.append((x, y, z))
                    bit = (x > 0) ^ (y > 0) ^ (z > 0)
                    sp.append(1 if bit else 2)
        return pts, sp
    if name == "hexprism":
        pts = []
        for z in (-0.9, 0.9):
            for k in range(6):
                a = 2.0 * math.pi * k / 6.0
                pts.append((1.4 * math.cos(a), 1.4 * math.sin(a), z))
        return pts, [1] * 12
    if name == "centered-icosa":
        pts = [(1.15 * c for c in p) for p in icosahedron()]
        pts = [tuple(p) for p in pts]
        pts.append((0.0, 0.0, 0.0))
        return pts, [1] * 12 + [2]
    raise ValueError(name)


def shape_mol(name):
    if name == "water":
        ang = math.radians(104.5)
        h1 = (0.957, 0.0, 0.0)
        h2 = (0.957 * math.cos(ang), 0.957 * math.sin(ang), 0.0)
        return [(0.0, 0.0, 0.0), h1, h2], [8, 1, 1]
    if name == "triangle":
        return polygon(3, 1.4), [1, 1, 1]
    if name == "square":
        return polygon(4, 1.5), [1, 1, 1, 1]
    if name == "pentagon":
        return polygon(5, 1.6), [1] * 5
    if name == "benzene":
        pts, sp = [], []
        for k in range(6):
            a = 2.0 * math.pi * k / 6.0
            ca, sa = math.cos(a), math.sin(a)
            pts.append((1.40 * ca, 1.40 * sa, 0.0))
            sp.append(6)
            pts.append((2.48 * ca, 2.48 * sa, 0.0))
            sp.append(1)
        return pts, sp
    if name == "co2":
        return [(-1.16, 0.0, 0.0), (0.0, 0.0, 0.0), (1.16, 0.0, 0.0)], [8, 6, 8]
    if name == "methane":
        raw = [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)]
        pts = [(0.0, 0.0, 0.0)]
        sp = [6]
        for p in raw:
            nrm = math.sqrt(sum(c * c for c in p))
            pts.append(tuple(1.09 * c / nrm for c in p))
            sp.append(1)
        return pts, sp
    if name == "ammonia":
        theta = math.radians(107.0)
        bond = 1.01
        c2 = (math.cos(theta) + 0.5) / 1.5
        alpha = math.acos(math.sqrt(c2))
        pts = [(0.0, 0.0, 0.0)]
        sp = [7]
        for k in range(3):
            a = 2.0 * math.pi * k / 3.0
            pts.append((
                bond * math.sin(alpha) * math.cos(a),
                bond * math.sin(alpha) * math.sin(a),
                bond * math.cos(alpha),
            ))
            sp.append(1)
        return pts, sp
    if name == "ethane":
        pts = [(0.0, 0.0, -0.77), (0.0, 0.0, 0.77)]
        sp = [6, 6]
        for k in range(3):
            a = 2.0 * math.pi * k / 3.0
            pts.append((math.cos(a), math.sin(a), -1.25))
            sp.append(1)
            a2 = a + math.pi / 3.0
            pts.append((math.cos(a2), math.sin(a2), 1.25))
            sp.append(1)
        return pts, sp
    if name == "diatomic":
        return [(0.0, 0.0, 0.0), (1.10, 0.0, 0.0)], [1, 1]
    raise ValueError(name)


def add_noise(pts, sigma, rng):
    if sigma == 0.0:
        return list(pts)
    out = []
    for p in pts:
        out.append((
            p[0] + rng.gauss(0.0, sigma),
            p[1] + rng.gauss(0.0, sigma),
            p[2] + rng.gauss(0.0, sigma),
        ))
    return out


def invert(order):
    inv = [0] * len(order)
    for j, src in enumerate(order):
        inv[src] = j
    return inv


class LibIRA:
    def __init__(self, path):
        if not path:
            raise SystemExit("pass --lib or set IRA_LIB to the libira shared library")
        self.lib = CDLL(path)
        buf = (c_char * 6)()
        date = c_int()
        self.lib.libira_get_version.argtypes = [POINTER(c_char), POINTER(c_int)]
        self.lib.libira_get_version.restype = None
        self.lib.libira_get_version(buf, pointer(date))
        self.version = bytes(buf[:5]).decode("ascii")
        self.date = int(date.value)
        if self.version != "2.2.0":
            raise SystemExit(f"unexpected libira version {self.version}")

    def match(self, sp1, xyz1, sp2, xyz2, cand1, cand2):
        n1 = len(sp1)
        n2 = len(sp2)
        if n1 > n2:
            raise RuntimeError(f"nat1 {n1} > nat2 {n2}")
        t1 = (c_int * n1)(*sp1)
        t2 = (c_int * n2)(*sp2)
        c1 = (c_double * (3 * n1))()
        c2 = (c_double * (3 * n2))()
        for i, p in enumerate(xyz1):
            c1[3 * i] = p[0]
            c1[3 * i + 1] = p[1]
            c1[3 * i + 2] = p[2]
        for i, p in enumerate(xyz2):
            c2[3 * i] = p[0]
            c2[3 * i + 1] = p[1]
            c2[3 * i + 2] = p[2]
        d1 = (c_int * n1)(*cand1)
        d2 = (c_int * n2)(*cand2)
        rmat = (c_double * 9)()
        tr = (c_double * 3)()
        perm = (c_int * n2)()
        hd = c_double()
        err = c_int()
        self.lib.libira_match.argtypes = [
            c_int, POINTER(c_int), POINTER(c_double), POINTER(c_int),
            c_int, POINTER(c_int), POINTER(c_double), POINTER(c_int),
            c_double,
            POINTER(POINTER(c_double * 9)),
            POINTER(POINTER(c_double * 3)),
            POINTER(POINTER(c_int * n2)),
            POINTER(c_double), POINTER(c_int),
        ]
        self.lib.libira_match.restype = None
        self.lib.libira_match(
            n1, t1, c1, d1, n2, t2, c2, d2, c_double(KMAX),
            pointer(rmat), pointer(tr), pointer(perm), pointer(hd), pointer(err),
        )
        R = [[rmat[3 * i + j] for j in range(3)] for i in range(3)]
        t = (tr[0], tr[1], tr[2])
        p = [int(perm[i]) for i in range(n2)]
        return R, t, p, float(hd.value), int(err.value)


def recon_hd(xyz1, xyz2, R, t, perm):
    worst = 0.0
    acc = 0.0
    n1 = len(xyz1)
    for i in range(n1):
        src = xyz2[perm[i]]
        placed = add(mul(R, src), t)
        d2 = dist(xyz1[i], placed) ** 2
        acc += d2
        worst = max(worst, math.sqrt(d2))
    rmsd = math.sqrt(acc / n1) if n1 else 0.0
    return worst, rmsd


def anchors_for(sp1, xyz1, sp2):
    n1 = len(sp1)
    n2 = len(sp2)
    if n1 == n2:
        cand1 = [-1] + [0] * (n1 - 1)
        cand2 = [-1] + [0] * (n2 - 1)
        return cand1, cand2, -1, [-1]
    c = centroid(xyz1)
    a1 = min(range(n1), key=lambda i: (dist(xyz1[i], c), i))
    want = sp1[a1]
    a2 = [i for i in range(n2) if sp2[i] == want]
    cand1 = [0] * n1
    cand1[0] = a1 + 1
    cand2 = [0] * n2
    for m, i in enumerate(a2):
        cand2[m] = i + 1
    return cand1, cand2, a1, a2


def build_geometry(spec, rng):
    kind = spec["kind"]
    mirror = bool(spec.get("mirror", False))
    noise = float(spec.get("noise", 0.0))
    transform = spec.get("transform", "rigid")
    if kind == "partial":
        parent, sp = random_cloud(rng, spec["N"], spec["nspec"])
        frag = grow(parent, spec["k"], rng)
        if transform == "identity" and not mirror:
            R = eye()
            t = (0.0, 0.0, 0.0)
            order = list(range(spec["N"]))
        else:
            R = random_rotation(rng, mirror)
            t = random_translation(rng)
            order = rng.sample(range(spec["N"]), spec["N"])
        moved = [add(mul(R, parent[src]), t) for src in order]
        moved_sp = [sp[src] for src in order]
        inv = invert(order)
        plant = [inv[frag[i]] for i in range(spec["k"])]
        role = spec["role"]
        if role == "reference":
            reference = [parent[i] for i in frag]
            ref_sp = [sp[i] for i in frag]
            mobile = moved
            mob_sp = moved_sp
        else:
            mobile = [parent[i] for i in frag]
            mob_sp = [sp[i] for i in frag]
            reference = moved
            ref_sp = moved_sp
        mobile = add_noise(mobile, noise, rng)
        shape = "fragment"
    else:
        if kind in ("identity", "asymmetric", "noise"):
            reference, ref_sp = random_cloud(rng, spec["n"], spec["nspec"])
            shape = "cloud"
        elif kind == "shell":
            reference, ref_sp = shape_shell(spec["shape"])
            shape = spec["shape"]
        elif kind == "molecule":
            reference, ref_sp = shape_mol(spec["shape"])
            shape = spec["shape"]
        else:
            raise ValueError(kind)
        n = len(reference)
        if transform == "identity" and not mirror:
            R = eye()
            t = (0.0, 0.0, 0.0)
            order = list(range(n))
        else:
            R = random_rotation(rng, mirror)
            t = random_translation(rng)
            order = rng.sample(range(n), n)
        mobile = [add(mul(R, reference[src]), t) for src in order]
        mob_sp = [ref_sp[src] for src in order]
        mobile = add_noise(mobile, noise, rng)
        plant = invert(order)
        role = "reference"
    return {
        "reference": reference,
        "ref_sp": ref_sp,
        "mobile": mobile,
        "mob_sp": mob_sp,
        "role": role,
        "plant": plant,
        "genrot": R,
        "gentr": t,
        "shape": shape,
        "noise": noise,
        "mirror": 1 if det3(R) < 0.0 else 0,
    }


def evaluate(lib, geom):
    if geom["role"] == "reference":
        sp1, xyz1 = geom["ref_sp"], geom["reference"]
        sp2, xyz2 = geom["mob_sp"], geom["mobile"]
    else:
        sp1, xyz1 = geom["mob_sp"], geom["mobile"]
        sp2, xyz2 = geom["ref_sp"], geom["reference"]
    if len(xyz1) > len(xyz2):
        raise RuntimeError("struc1 is larger than struc2")
    cand1, cand2, a1, a2 = anchors_for(sp1, xyz1, sp2)
    if a1 != -1 and not a2:
        return None
    R, t, perm, hd, cerr = lib.match(sp1, xyz1, sp2, xyz2, cand1, cand2)
    valid = cerr == 0
    recon = float("nan")
    rmsd = float("nan")
    det = float("nan")
    orth = float("nan")
    bijective = 0
    if valid:
        if len(perm) != len(xyz2) or sorted(perm) != list(range(len(xyz2))):
            bijective = 0
            valid = False
        else:
            bijective = 1
            if any(perm[i] < 0 or perm[i] >= len(xyz2) for i in range(len(xyz1))):
                valid = False
            else:
                recon, rmsd = recon_hd(xyz1, xyz2, R, t, perm)
                if abs(recon - hd) > 1e-6:
                    raise RuntimeError(
                        f"convention mismatch reported {hd} reconstructed {recon}"
                    )
                det = det3(R)
                orth = orth_err(R)
    return {
        "R": R, "t": t, "perm": perm, "hd": hd, "cerr": cerr,
        "valid": valid, "recon": recon, "rmsd": rmsd, "det": det,
        "orth": orth, "bijective": bijective, "anchor1": a1, "anchor2": a2,
        "n1": len(xyz1), "n2": len(xyz2),
    }


def acceptable(spec, geom, result):
    if result is None:
        return False
    if spec.get("allow_fail") and result["cerr"] != 0:
        return True
    if not result["valid"]:
        return False
    if abs(result["recon"] - result["hd"]) > 1e-6:
        return False
    exact = float(spec.get("noise", 0.0)) == 0.0 and not spec.get("allow_fail")
    if exact and result["hd"] > 1e-4:
        return False
    if spec["kind"] == "identity":
        if result["perm"] != list(range(len(result["perm"]))):
            return False
        if max(abs(result["t"][k]) for k in range(3)) > 1e-6:
            return False
        if any(abs(result["R"][i][j] - (1.0 if i == j else 0.0)) > 1e-6 for i in range(3) for j in range(3)):
            return False
    return True


def realize(lib, spec, rng):
    attempts = spec.get("attempts", 8 if spec.get("allow_fail") else 12)
    last = None
    for _ in range(attempts):
        geom = build_geometry(spec, rng)
        result = evaluate(lib, geom)
        last = (geom, result)
        if acceptable(spec, geom, result):
            return geom, result
        if spec.get("allow_fail"):
            break
    return last


def emit_case(fh, idx, spec, geom, result):
    def line(key, value):
        fh.write(f"{key} {value}\n")

    fh.write(f"CASE {idx}\n")
    line("KIND", spec["kind"])
    line("SHAPE", geom["shape"])
    line("NOISE", num(geom["noise"]))
    line("MIRROR", str(geom["mirror"]))
    line("NREF", str(len(geom["reference"])))
    line("NMOB", str(len(geom["mobile"])))
    line("ROLE1", geom["role"])
    line("KMAX", num(KMAX))
    line("VALID", "1" if result["valid"] else "0")
    line("CERR", str(result["cerr"]))
    line("BIJECTIVE", str(result["bijective"]))
    if result["valid"]:
        line("HD", num(result["hd"]))
        line("RMSD", num(result["rmsd"]))
        line("DET", num(result["det"]))
        line("ORTH", num(result["orth"]))
        line("RECON", num(result["recon"]))
    else:
        line("HD", "nan")
        line("RMSD", "nan")
        line("DET", "nan")
        line("ORTH", "nan")
        line("RECON", "nan")
    line("ANCHOR1", str(result["anchor1"]))
    if result["anchor2"] == [-1]:
        line("ANCHOR2", "-1")
    else:
        line("ANCHOR2", " ".join(str(i) for i in result["anchor2"]))
    line("SPECREF", " ".join(str(s) for s in geom["ref_sp"]))
    line("XYZREF", toks(flat_xyz(geom["reference"])))
    line("SPECMOB", " ".join(str(s) for s in geom["mob_sp"]))
    line("XYZMOB", toks(flat_xyz(geom["mobile"])))
    if result["valid"]:
        line("ROT", toks(result["R"][i][j] for i in range(3) for j in range(3)))
        line("TR", toks(result["t"]))
        line("PERM", " ".join(str(p) for p in result["perm"]))
    else:
        line("ROT", "nan")
        line("TR", "nan")
        line("PERM", "nan")
    line("PLANT", " ".join(str(p) for p in geom["plant"]))
    line("GENROT", toks(geom["genrot"][i][j] for i in range(3) for j in range(3)))
    line("GENTR", toks(geom["gentr"]))
    fh.write("END\n")


def cpu_model():
    try:
        with open("/proc/cpuinfo", "r", encoding="ascii", errors="replace") as fh:
            for row in fh:
                if row.lower().startswith("model name"):
                    return " ".join(row.split(":", 1)[1].split())
    except OSError:
        return "unknown"
    return "unknown"


def gfortran_version():
    return "13.3.0"


def write_set(lib, path, profile, seed):
    specs = public_specs()
    rng = random.Random(seed)
    t0 = time.perf_counter()
    cases = []
    for spec in specs:
        ts = time.perf_counter()
        geom, result = realize(lib, spec, rng)
        dt = time.perf_counter() - ts
        cases.append((spec, geom, result, dt))
        flag = "ok" if result and result["valid"] else f"cerr={None if result is None else result['cerr']}"
        hd = float("nan") if not result or not result["valid"] else result["hd"]
        print(
            f"{len(cases):3d} {spec['kind']:10} {geom['shape']:16} "
            f"n={len(geom['reference']):3d}/{len(geom['mobile']):3d} {flag:10} "
            f"hd={hd:.3e} {dt:.2f}s",
            file=sys.stderr,
        )
    header = [
        "IRA-REF 1",
        "SOURCE IterativeRotationsAssignments IRA_v2.2.0 2b2fc312569a5a50183ca82b2f260ebaaf87c508",
        f"VERSION {lib.version} {lib.date}",
        f"KMAX {num(KMAX)}",
        f"SEED {seed}",
        f"PROFILE {profile}",
        f"NCASES {len(cases)}",
        f"CPU {cpu_model()}",
        f"FORTRAN gfortran {gfortran_version()} -Ofast -ffast-math -funroll-loops -march=native",
        "LAPACK liblapack 3.12.0 libblas 3.12.0",
    ]
    with open(path, "w", encoding="ascii") as fh:
        for row in header:
            fh.write(row + "\n")
        for i, (spec, geom, result, _) in enumerate(cases):
            emit_case(fh, i, spec, geom, result)
    size = os.path.getsize(path)
    n_ok = sum(1 for _, _, r, _ in cases if r and r["valid"])
    n_fail = len(cases) - n_ok
    exact_hd = [
        r["hd"] for s, _, r, _ in cases
        if r and r["valid"] and float(s.get("noise", 0.0)) == 0.0 and not s.get("allow_fail")
    ]
    print(
        f"wrote {path} bytes={size} cases={len(cases)} valid={n_ok} "
        f"invalid={n_fail} max_exact_hd={max(exact_hd) if exact_hd else float('nan'):.3e} "
        f"seconds={time.perf_counter() - t0:.1f}",
        file=sys.stderr,
    )
    if profile == "public" and size > 390000:
        raise SystemExit(f"public file is {size} bytes, above 390000")
    check_file(path)
    return cases


def parse_nums(tokens):
    return [float(t) for t in tokens]


def check_file(path):
    text = open(path, "r", encoding="ascii").read().splitlines()
    i = 0
    while not text[i].startswith("CASE "):
        i += 1
    n = 0
    worst = 0.0
    while i < len(text):
        if not text[i].startswith("CASE "):
            raise SystemExit(f"expected CASE at {i}")
        rec = {}
        i += 1
        while text[i] != "END":
            key, *rest = text[i].split()
            rec[key] = rest
            i += 1
        i += 1
        n += 1
        if rec["VALID"][0] != "1":
            continue
        nref = int(rec["NREF"][0])
        nmob = int(rec["NMOB"][0])
        xref = parse_nums(rec["XYZREF"])
        xmob = parse_nums(rec["XYZMOB"])
        if len(xref) != 3 * nref or len(xmob) != 3 * nmob:
            raise SystemExit(f"coord length case {rec}")
        ref = [tuple(xref[3 * k: 3 * k + 3]) for k in range(nref)]
        mob = [tuple(xmob[3 * k: 3 * k + 3]) for k in range(nmob)]
        rot = parse_nums(rec["ROT"])
        R = [rot[0:3], rot[3:6], rot[6:9]]
        t = tuple(parse_nums(rec["TR"]))
        perm = [int(p) for p in rec["PERM"]]
        if rec["ROLE1"][0] == "reference":
            xyz1, xyz2 = ref, mob
        else:
            xyz1, xyz2 = mob, ref
        hd, rmsd = recon_hd(xyz1, xyz2, R, t, perm)
        reported = float(rec["HD"][0])
        gap = abs(hd - reported)
        worst = max(worst, gap)
        if gap > 1e-8:
            raise SystemExit(f"reread gap {gap} case {n-1}")
        if abs(rmsd - float(rec["RMSD"][0])) > 1e-8:
            raise SystemExit(f"rmsd gap case {n-1}")
    print(f"reread {n} cases, max hd gap {worst:.3e}", file=sys.stderr)


def public_specs():
    specs = []

    def add(**kw):
        specs.append(kw)

    for n, ns in ((5, 1), (8, 2), (15, 1), (30, 3), (48, 2), (60, 4)):
        add(kind="identity", n=n, nspec=ns, transform="identity", shape="cloud")
    sizes = (5, 6, 7, 9, 11, 13, 16, 18, 21, 24, 27, 30, 33, 36, 40, 44, 48, 52, 55, 58, 60, 25)
    species = (1, 2, 3, 4, 1, 2, 3, 4, 2, 3, 1, 4, 2, 1, 3, 4, 2, 3, 1, 4, 2, 3)
    for n, ns in zip(sizes, species):
        add(kind="asymmetric", n=n, nspec=ns, transform="rigid")
    for name in (
        "octahedron", "cube", "icosahedron", "tetrahedron",
        "bipyramid", "nacl", "hexprism", "centered-icosa",
    ):
        add(kind="shell", shape=name, transform="rigid")
    for name in (
        "water", "triangle", "square", "pentagon", "benzene",
        "co2", "methane", "ammonia", "ethane", "diatomic",
    ):
        kw = dict(kind="molecule", shape=name, transform="rigid")
        if name in ("co2", "diatomic"):
            kw["allow_fail"] = True
            kw["attempts"] = 1
        add(**kw)
    for n, ns in ((9, 2), (12, 1), (20, 3), (36, 4)):
        add(kind="asymmetric", n=n, nspec=ns, transform="rigid", mirror=True)
    for name in ("octahedron", "icosahedron"):
        add(kind="shell", shape=name, transform="rigid", mirror=True)
    for name in ("methane", "water", "pentagon", "benzene"):
        add(kind="molecule", shape=name, transform="rigid", mirror=True)
    for n, ns, sig in (
        (8, 1, 0.02), (12, 2, 0.05), (16, 1, 0.08), (20, 3, 0.10),
        (14, 2, 0.15), (24, 1, 0.20), (10, 4, 0.25), (30, 2, 0.30),
        (40, 1, 0.05), (18, 3, 0.12), (7, 1, 0.02), (45, 2, 0.18),
    ):
        add(kind="noise", n=n, nspec=ns, noise=sig, transform="rigid")
    for N, k, ns, sig, role, mir in (
        (20, 5, 1, 0.0, "reference", False),
        (24, 6, 2, 0.0, "reference", False),
        (30, 8, 1, 0.0, "reference", False),
        (36, 10, 3, 0.0, "reference", False),
        (40, 12, 2, 0.0, "reference", False),
        (48, 15, 1, 0.0, "reference", False),
        (60, 18, 4, 0.0, "reference", False),
        (80, 20, 2, 0.0, "reference", False),
        (28, 9, 2, 0.02, "reference", False),
        (44, 14, 1, 0.05, "mobile", False),
        (32, 7, 3, 0.0, "mobile", True),
        (52, 16, 2, 0.0, "mobile", False),
    ):
        add(kind="partial", N=N, k=k, nspec=ns, noise=sig, role=role, mirror=mir, transform="rigid")
    if len(specs) != 80:
        raise SystemExit(f"public profile has {len(specs)} specs")
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=DEFAULT_LIB)
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=PUBLIC_SEED)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check_file(args.output)
        return
    seed = args.seed
    # Fortran diagnostics use C stdout. Keep them off the data file.
    log_path = args.output + ".libira.log"
    log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(log_fd, 1)
    lib = LibIRA(args.lib)
    write_set(lib, args.output, "public", seed)


if __name__ == "__main__":
    main()
