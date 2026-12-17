"""Readers of the motion and intensity ground truth of the new DCE-MOBY data, and the fixed
reference points of the time activity curves.

Data: dce-mobyx/pipeline2 (plan of 2026-12-11, Section 1). Besides `p0/` (training data,
read by moby_source.SourceFrames) and `p0_ref/` (the same frames in the reference
configuration, SourceFrames(kind="p0_ref")), the folder holds

    disp/disp_XXXXX.h5         `displacement` (x, y, z, 3) mm on the reference grid: the
                               point X of respiratory phase 0 moves to X + u_i(X) at phase i
                               (u_0 = 0); every frame of phase i uses u_i.
    indicator/indicator_XXXXX.h5      partial-volume indicators (x, y, z) per tissue, in the
                                      current configuration of phase i
    indicator/indicator_XXXXX_ref.h5  the same in the reference configuration; the plan uses
                                      only these (all phases should be identical:
                                      evaluation/moby_truth_checks.py checks it)

The spatial grid is the one of p0: the same fov, spacing and voxel centers.
"""
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import center_of_mass, distance_transform_edt, generate_binary_structure, label

from .moby_slice import SHARED_ATTRIBUTES, check_same, find_phases, read_attributes


TRUTH_TISSUES = ("artery", "tumor", "tumor_core")
# Indicators are partial volumes; "chi = 1" (wholly inside) allows for float rounding.
FULL = 1 - 1e-6
# File component of the model's x, y and z displacement. Confirmed 2026-12-16 by
# moby_truth_checks (warp of p0 against p0_ref, eq. 1; PROGRESS.md): the file's components
# follow its own x, y, z axes with the forward sign, best of the 48 orders and signs at
# phases 25 and 130, residual smallest at the nominal size (scale 1.0-1.1).
DISPLACEMENT_COMPONENTS = (0, 1, 2)
# Half width (voxels) of the box around the tumor-core centroid in which artery pieces
# are taken, as `plot_TAC.py` in the data folder (slices int(c - 40) to int(c + 40)).
ARTERY_BOX_HALF_WIDTH = 40


def region_slices(box_start, box_shape, source_shape):
    """(x, y, z) slices of a box, or of the whole volume when both are None."""
    if box_start is None:
        return tuple(slice(0, int(n)) for n in source_shape)
    return tuple(slice(int(a), int(a + n)) for a, n in zip(box_start, box_shape))


class PhaseDisplacements:
    """u_i(X) of every respiratory phase i, restricted to a region (see moby_source.SourceFrames)."""

    def __init__(self, root, box_start=None, box_shape=None, components=DISPLACEMENT_COMPONENTS):
        self.files = find_phases(Path(root) / "disp", "disp", "displacement", "phase", None)
        first = next(iter(self.files.values()))
        with h5py.File(first, "r") as f:
            dataset = f["displacement"]
            if dataset.ndim != 4 or dataset.shape[3] != 3:
                raise ValueError(f"{first}: expected displacement (x, y, z, 3), got {dataset.shape}")
            self.source_shape = dataset.shape[:3]
            self.geometry = read_attributes(dataset, SHARED_ATTRIBUTES)
            if dataset.attrs.get("units", "mm") != "mm":
                raise ValueError(f"{first}: displacement units {dataset.attrs['units']!r}, expected mm")
        self.region = region_slices(box_start, box_shape, self.source_shape)
        self.components = list(components)
        if sorted(self.components) != [0, 1, 2]:
            raise ValueError(f"components must be a permutation of 0, 1, 2, got {components}")

    @property
    def phases(self):
        return sorted(self.files)

    def read(self, phase):
        """u of one phase in the region: (x, y, z, 3) float32 mm, components along x, y, z."""
        with h5py.File(self.files[phase], "r") as f:
            dataset = f["displacement"]
            if dataset.shape[:3] != self.source_shape:
                raise ValueError(f"{self.files[phase]}: shape {dataset.shape} differs from {self.source_shape}")
            check_same(self.geometry, read_attributes(dataset, SHARED_ATTRIBUTES), self.files[phase])
            values = dataset[self.region + (slice(None),)]
        return np.ascontiguousarray(values[..., self.components])


def indicator_files(root, reference):
    """Respiratory phase -> indicator file, current (reference=False) or reference configuration."""
    return find_phases(Path(root) / "indicator", "indicator", TRUTH_TISSUES[0], "phase", None,
                       suffix="_ref" if reference else "")


def read_indicators(path, tissues=TRUTH_TISSUES, region=None):
    """{tissue: (x, y, z) float32} of one indicator file, whole volume or a region."""
    with h5py.File(path, "r") as f:
        return {tissue: f[tissue][region if region is not None else ()] for tissue in tissues}


def reference_indicators(root, tissues=TRUTH_TISSUES, phase=0):
    """chi^ref_c of the whole volume, from the reference file of one phase (default phase 0)."""
    return read_indicators(indicator_files(root, reference=True)[phase], tissues)


def deepest_voxel(inside, depth):
    """The voxel of `inside` with the largest `depth`; ties go to the first in C order.

    Returns (index tuple, depth there, number of tied voxels)."""
    values = np.where(inside, depth, -np.inf)
    flat = int(np.argmax(values))  # numpy returns the first maximum
    best = values.flat[flat]
    if not np.isfinite(best):
        raise ValueError("The region has no voxel wholly inside")
    ties = int(np.count_nonzero(values == best))
    return tuple(int(i) for i in np.unravel_index(flat, inside.shape)), float(best), ties


def artery_box(tumor_core, shape, half_width=ARTERY_BOX_HALF_WIDTH):
    """Slices of the box around the tumor-core centroid, as roi_box in `plot_TAC.py`."""
    center = center_of_mass(tumor_core)
    return tuple(slice(max(int(c - half_width), 0), min(int(c + half_width), n)) for c, n in zip(center, shape)), center


def reference_points(indicators, spacing, connectivity, half_width=ARTERY_BOX_HALF_WIDTH):
    """Fixed reference points of the time activity curves (plan eq. 10).

    For a region c the point is the voxel wholly inside (chi^ref_c = 1) that is farthest
    from {chi^ref_c < 1}; the distance is the Euclidean distance between voxel centers
    (distance_transform_edt of the wholly-inside mask, computed on the whole volume so a
    box face is not a boundary). Tumor core and tumor shell: one point each. Artery: one
    point per piece, a connected part of the wholly-inside artery voxels in the box of
    `half_width` voxels around the tumor-core centroid; connectivity 6 (faces) or 26
    (faces, edges and corners), or None for no artery points.

    indicators: {tissue: (x, y, z)} of the whole volume. Returns (list of dicts, the
    artery box's description or None).
    """
    if connectivity not in (6, 26, None):
        raise ValueError(f"connectivity must be 6, 26 or None, got {connectivity}")
    points = []
    depth = {}
    for tissue in ("tumor_core", "tumor") + (("artery",) if connectivity else ()):
        full = indicators[tissue] >= FULL
        depth[tissue] = (full, distance_transform_edt(full))
    for tissue in ("tumor_core", "tumor"):
        full, distance = depth[tissue]
        voxel, d, ties = deepest_voxel(full, distance)
        points.append(dict(name=tissue, region=tissue, voxel=list(voxel), depth_voxels=d,
                           depth_mm=d * float(spacing), region_voxels=int(full.sum()), ties=ties))
    if connectivity is None:
        return points, None
    box, center = artery_box(indicators["tumor_core"], indicators["artery"].shape, half_width)
    full, distance = depth["artery"]
    structure = generate_binary_structure(3, 1 if connectivity == 6 else 3)
    pieces, count = label(full[box], structure=structure)
    offset = np.array([s.start for s in box])
    for piece in range(1, count + 1):
        local, d, ties = deepest_voxel(pieces == piece, distance[box])
        points.append(dict(name=f"artery_{piece}", region="artery", voxel=(offset + local).tolist(),
                           depth_voxels=d, depth_mm=d * float(spacing),
                           region_voxels=int(np.count_nonzero(pieces == piece)), ties=ties))
    box_info = dict(slices=[[s.start, s.stop] for s in box], tumor_core_centroid=[float(c) for c in center],
                    half_width=half_width, connectivity=connectivity, pieces=count)
    return points, box_info
