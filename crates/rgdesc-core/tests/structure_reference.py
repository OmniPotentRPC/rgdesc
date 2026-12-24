"""Classes and template fits of displaced crystals and an icosahedron from other programs.

    git clone https://github.com/pmla/polyhedral-template-matching ptm
    git -C ptm checkout 162cc83401bee802cebe987bdbf3db2a3c1b1e71
    g++ -O2 -shared -fPIC -o libptm.so ptm/ptm_*.cpp
    python structure_reference.py ./libptm.so > structure_reference.txt

The common-neighbour analysis is that of OVITO (pip install ovito==3.18.0). The template
matching is the library of the authors of the method. It takes the neighbours of an atom in the
order of their distance here.
"""

import ctypes
import itertools
import math
import sys
from collections import Counter

import numpy as np
import ovito
from ovito.data import DataCollection
from ovito.modifiers import CommonNeighborAnalysisModifier as Cna
from ovito.modifiers import CreateBondsModifier

NEAREST = 2.5
CLOSE_PACKED = (1 + math.sqrt(2)) / 2 * NEAREST
BODY_CENTRED = CLOSE_PACKED * 2 / math.sqrt(3)


def crystal(unit, basis, cells):
    corners = itertools.product(*map(range, cells))
    sites = [
        np.add(corner, site) @ unit for corner in corners for site in np.array(basis)
    ]
    return np.array(sites), np.diag(cells) @ unit


def close_packed(stacking, cells):
    """Layers normal to z whose atoms are at the places 0, 1 and 2."""
    height = math.sqrt(2 / 3)
    unit = np.array(
        [[1, 0, 0], [-0.5, math.sqrt(0.75), 0], [0, 0, height * len(stacking)]]
    )
    basis = [[p / 3, 2 * p / 3, k / len(stacking)] for k, p in enumerate(stacking)]
    return crystal(unit, basis, cells)


def icosahedron():
    """An atom with a shell of 12 and one of 42 neighbours."""
    golden = (1 + math.sqrt(5)) / 2
    corners = [
        np.roll([0, a, b * golden], k) / math.hypot(1, golden)
        for k, a, b in itertools.product(range(3), [1, -1], [1, -1])
    ]
    pairs = itertools.combinations(corners, 2)
    edges = [a + b for a, b in pairs if np.linalg.norm(a - b) < 1.1]
    return np.array([np.zeros(3), *corners, *(2 * np.array(corners)), *edges]), None


def rotation(random):
    w, x, y, z = (lambda q: q / np.linalg.norm(q))(random.standard_normal(4))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def common_neighbours(positions, cell, cutoff):
    data = DataCollection()
    data.create_cell(np.eye(3) if cell is None else cell.T, pbc=[cell is not None] * 3)
    data.create_particles(count=len(positions)).create_property(
        "Position", data=positions
    )
    kinds = ["other", "fcc", "hcp", "bcc", "ico"]
    names = {int(getattr(Cna.Type, kind.upper())): kind for kind in kinds}
    classes = []
    for mode in Cna.Mode.FixedCutoff, Cna.Mode.AdaptiveCutoff:
        found = data.clone()
        found.apply(Cna(mode=mode, cutoff=cutoff))
        classes.append([names[k] for k in found.particles["Structure Type"]])
    data.apply(CreateBondsModifier(cutoff=cutoff))
    data.apply(Cna(mode=Cna.Mode.BondBased))
    pairs = Counter(
        tuple(map(int, row[:2])) for row in data.particles.bonds["CNA Indices"]
    )
    return classes, pairs


class Templates:
    NAMES = ["other", "fcc", "hcp", "bcc", "ico", "sc"]

    def __init__(self, path):
        self.library = ctypes.CDLL(path)
        self.library.ptm_initialize_local.restype = ctypes.c_void_p
        if self.library.ptm_initialize_global() != 0:
            raise RuntimeError("the library did not start")
        self.handle = ctypes.c_void_p(self.library.ptm_initialize_local())
        self.callback = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
        )

    def match(self, positions, cell):
        """Class, deviation, quaternion and nearest distance of every atom."""
        shifts = np.zeros((1, 3))
        if cell is not None:
            shifts = np.array(list(itertools.product(range(-3, 4), repeat=3))) @ cell
        images = (positions[:, None] + shifts).reshape(-1, 3)

        def neighbours(_data, _unused, atom, count, order, indices, numbers, points):
            vectors = images - positions[atom]
            nearest = np.argsort(np.linalg.norm(vectors, axis=1), kind="stable")[:count]
            for k, image in enumerate(nearest):
                order[k] = k
                indices[k] = image // len(shifts)
                numbers[k] = 0
                for axis in range(3):
                    points[3 * k + axis] = vectors[image, axis]
            return len(nearest)

        callback = self.callback(neighbours)
        kinds = (
            0b11111  # face-centred, hexagonal, body-centred, icosahedral, simple cubic
        )
        all_atoms = []
        for atom in range(len(positions)):
            kind = ctypes.c_int32()
            scale, rmsd, distance = (ctypes.c_double() for _ in range(3))
            quaternion = (ctypes.c_double * 4)()
            none = ctypes.c_void_p()
            result = self.library.ptm_index(
                self.handle,
                ctypes.c_size_t(atom),
                callback,
                none,
                ctypes.c_int32(kinds),
                ctypes.c_bool(False),
                ctypes.byref(kind),
                none,
                ctypes.byref(scale),
                ctypes.byref(rmsd),
                quaternion,
                *[none] * 4,
                ctypes.byref(distance),
                *[none] * 4,
            )
            if result != 0:
                raise RuntimeError(f"atom {atom}: error {result}")
            numbers = [rmsd.value, *quaternion, distance.value]
            all_atoms.append(
                (self.NAMES[kind.value], numbers if kind.value else [0.0] * 6)
            )
        return all_atoms


def main():
    templates = Templates(sys.argv[1])
    random = np.random.default_rng(20261223)
    third = 1 / math.sqrt(3)
    systems = [
        ("fcc", close_packed([0, 1, 2], [3, 3, 1]), CLOSE_PACKED, [0.03, 0.07]),
        (
            "double_hcp",
            close_packed([0, 1, 0, 2], [3, 3, 1]),
            CLOSE_PACKED,
            [0.03, 0.07],
        ),
        (
            "bcc",
            crystal(2 * third * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]], [3, 3, 3]),
            BODY_CENTRED,
            [0.03, 0.07],
        ),
        ("sc", crystal(np.eye(3), [[0, 0, 0]], [3, 3, 3]), CLOSE_PACKED, [0.03, 0.07]),
        ("icosahedron", icosahedron(), CLOSE_PACKED, [0.02, 0.05]),
    ]
    print(
        "# Written by structure_reference.py, which says where the numbers come from."
    )
    print(f"# OVITO {ovito.version_string}, polyhedral-template-matching 162cc83.")
    print("#")
    print(
        "# A system has a name, the number of atoms, the cutoff of the analysis with one"
    )
    print(
        "# cutoff, three lattice vectors (zero for a cluster), and the number of bonds with"
    )
    print("# a number of common neighbours and of bonds between them (`4,2:192`).")
    print(
        "# An atom has its position, the class with one cutoff, the class with a cutoff for"
    )
    print(
        "# every atom, and of the closest template the class, the deviation, the quaternion"
    )
    print("# (w, x, y, z) and the distance of the nearest neighbours.")
    for name, (sites, cell), cutoff, deviations in systems:
        for deviation in deviations:
            turn = rotation(random).T
            noise = deviation * random.standard_normal(sites.shape)
            positions = np.round(NEAREST * (sites + noise) @ turn, 6)
            vectors = None if cell is None else np.round(NEAREST * cell @ turn, 6)
            classes, pairs = common_neighbours(positions, vectors, cutoff)
            fits = templates.match(positions, vectors)
            print(f"system {name}_{deviation} {len(positions)} {cutoff:.6f}")
            for row in np.zeros((3, 3)) if vectors is None else vectors:
                print("vector", *(f"{x:.6f}" for x in row))
            print(
                "bonds",
                *(f"{a},{b}:{count}" for (a, b), count in sorted(pairs.items())),
            )
            for position, fixed, adaptive, (kind, numbers) in zip(
                positions, *classes, fits
            ):
                fields = [f"{x:.6f}" for x in position], [fixed, adaptive, kind]
                print("atom", *fields[0], *fields[1], *(f"{x:.10f}" for x in numbers))


if __name__ == "__main__":
    main()
