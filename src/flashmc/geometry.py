"""Axial LPS geometry and the MCsquare-specific MHD convention.

Arrays are always [z, y, x]; spatial metadata is always [x, y, z].
Native MCsquare MHD files are NOT ordinary DICOM-LPS images.
See the OpenTPS mcsquareIO source linked in README for the convention.
"""
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np

AXIAL = np.array([1., 0., 0., 0., 1., 0.])


@dataclass(frozen=True)
class Grid:
    size: tuple[int, int, int]
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]  # center of voxel (0, 0, 0) in LPS

    def __post_init__(self):
        if len(self.size) != 3 or any(not isinstance(n, (int, np.integer)) or n < 1 for n in self.size):
            raise ValueError("Grid size must contain three positive integers")
        if len(self.spacing) != 3 or len(self.origin) != 3:
            raise ValueError("Grid spacing and origin must have three components")
        if not np.isfinite(self.spacing).all() or min(self.spacing) <= 0 or not np.isfinite(self.origin).all():
            raise ValueError("Invalid grid spacing or origin")

    @property
    def shape(self):
        return self.size[::-1]

    @property
    def center(self):
        return tuple(np.array(self.origin) + (np.array(self.size) - 1) * np.array(self.spacing) / 2)

    def native_offset(self):
        x, y, z = self.origin
        dx, dy, dz = self.spacing
        return (x - dx / 2, -y - (self.size[1] - .5) * dy, z - dz / 2)

    @classmethod
    def from_native(cls, size, spacing, offset):
        x, y, z = offset
        dx, dy, dz = spacing
        return cls(size, spacing, (x + dx / 2, -y - (size[1] - .5) * dy, z + dz / 2))

    def native_isocenter(self, iso):
        iso = np.asarray(iso, dtype=float)
        if iso.shape != (3,) or not np.isfinite(iso).all():
            raise ValueError("Isocenter must contain three finite LPS coordinates in mm")
        p = iso - self.origin + np.array(self.spacing) / 2
        extent = np.array(self.size) * self.spacing
        if np.any(p < -1e-5) or np.any(p > extent + 1e-5):
            raise ValueError("Isocenter outside CT volume; check CT and plan registration")
        p[1] = extent[1] - p[1]
        return tuple(p)

    def same_as(self, other, atol=1e-4):
        return self.size == other.size and np.allclose(self.spacing, other.spacing, atol=atol, rtol=0) and np.allclose(self.origin, other.origin, atol=atol, rtol=0)


@dataclass
class Volume:
    data: np.ndarray
    grid: Grid
    frame_uid: str | None = None

    def __post_init__(self):
        if self.data.shape != self.grid.shape or not np.isfinite(self.data).all():
            raise ValueError("Volume has incorrect shape or nonfinite values")


def _header(path):
    fields = {}
    for line in Path(path).read_text(encoding="ascii").splitlines():
        line = line.split("#", 1)[0]
        if "=" in line:
            k, v = line.split("=", 1)
            fields[k.strip()] = v.strip()
    return fields


def read_mhd(path, *, native=False):
    """Read a scalar, uncompressed, axis-aligned MHD + RAW pair."""
    path = Path(path)
    h = _header(path)
    if h.get("NDims") != "3" or h.get("ElementNumberOfChannels", "1") != "1":
        raise ValueError("Only scalar 3-D MHD is supported")
    if h.get("CompressedData", "False").lower() != "false" or h.get("BinaryData", "True").lower() != "true":
        raise ValueError("Use an uncompressed binary MHD/RAW pair")
    if h.get("Override", "False").lower() != "false":
        raise ValueError("Native MHD material override is unsupported; use explicit HU calibration instead")
    if h.get("HeaderSize", "0") != "0":
        raise ValueError("MHD with nonzero HeaderSize is unsupported")
    if not np.allclose(np.array(h.get("TransformMatrix", "1 0 0 0 1 0 0 0 1").split(), float), np.eye(3).ravel(), atol=1e-6, rtol=0):
        raise ValueError("Only identity-direction MHD supported")
    size = tuple(map(int, h["DimSize"].split()))
    spacing = tuple(map(float, h["ElementSpacing"].split()))
    origins = [tuple(map(float, h[k].split())) for k in ("Offset", "Origin", "Position") if k in h]
    if not origins:
        raise ValueError("MHD must explicitly specify spatial offset/origin")
    if any(not np.allclose(origins[0], a, atol=1e-6, rtol=0) for a in origins[1:]):
        raise ValueError("Conflicting MHD origins")
    grid = Grid.from_native(size, spacing, origins[0]) if native else Grid(size, spacing, origins[0])
    types = {"MET_FLOAT": "f4", "MET_DOUBLE": "f8", "MET_SHORT": "i2", "MET_USHORT": "u2", "MET_INT": "i4", "MET_UINT": "u4", "MET_CHAR": "i1", "MET_UCHAR": "u1"}
    if h.get("ElementType") not in types:
        raise ValueError("Unsupported MHD element type")
    endian = ">" if h.get("ElementByteOrderMSB", h.get("BinaryDataByteOrderMSB", "False")).lower() == "true" else "<"
    dtype = np.dtype(endian + types[h["ElementType"]])
    raw_name = h["ElementDataFile"]
    if raw_name.upper() in {"LOCAL", "LIST"} or "%" in raw_name:
        raise ValueError("Use one separate RAW file")
    raw = path.parent / raw_name
    if raw.stat().st_size != math.prod(size) * dtype.itemsize:
        raise ValueError(f"RAW size does not match MHD header: {raw.name}")
    data = np.fromfile(raw, dtype=dtype).reshape(grid.shape)
    if native:
        data = data[:, ::-1, ::-1].copy()
    return Volume(data, grid)


def write_mhd(path, volume, *, native=False):
    """Write float32 MHD/RAW; native=True applies MCsquare's two array flips."""
    path = Path(path)
    if path.suffix.lower() != ".mhd":
        raise ValueError("Output must end in .mhd")
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = path.with_suffix(".raw")
    g = volume.grid
    data = volume.data[:, ::-1, ::-1] if native else volume.data
    data = np.asarray(data, dtype="<f4")
    if not np.isfinite(data).all():
        raise ValueError("Float32 conversion produced nonfinite values")
    data.tofile(raw)
    offset = g.native_offset() if native else g.origin
    fmt = lambda seq: " ".join(f"{x:.12g}" for x in seq)
    header = ["ObjectType = Image", "NDims = 3", "BinaryData = True", "CompressedData = False",
              "TransformMatrix = 1 0 0 0 1 0 0 0 1", "ElementByteOrderMSB = False",
              f"DimSize = {fmt(g.size)}", f"ElementSpacing = {fmt(g.spacing)}", f"Offset = {fmt(offset)}",
              "ElementType = MET_FLOAT", f"ElementDataFile = {raw.name}"]
    path.write_text("\n".join(header) + "\n", encoding="ascii")
