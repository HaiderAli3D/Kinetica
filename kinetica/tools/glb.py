"""Read STL files and write binary glTF (GLB) files with numpy only.

    tris = read_stl("part.stl")              # n x 3 x 3 float32, as in the file
    verts, faces = weld(tris)                # shared vertices, n x 3 indices
    write_glb("part.glb", verts, faces, color="#2f343c")
    verts, faces, info = read_glb("part.glb")

The GLB holds one mesh with one primitive: positions (float32) and triangle indices
(16 bit when the vertex count allows, else 32 bit), and one material with a base colour.
With normals (crease() makes them) a viewer shades curved faces smoothly and keeps sharp edges
sharp; without, it shades each triangle flat.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_STL_RECORD = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
_GLB_MAGIC = 0x46546C67        # "glTF"
_CHUNK_JSON = 0x4E4F534A       # "JSON"
_CHUNK_BIN = 0x004E4942        # "BIN"
_FLOAT, _USHORT, _UINT = 5126, 5123, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963


def read_stl(path: str | Path) -> np.ndarray:
    """Triangles of an STL file, binary or text, as an n x 3 x 3 float32 array."""
    path = Path(path)
    data = path.read_bytes()
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + 50 * n:
            rec = np.frombuffer(data, dtype=_STL_RECORD, count=n, offset=84)
            tris = np.array(rec["v"], dtype=np.float32)
            return _finite(tris, path)
    head = data[:512].lstrip().lower()
    if not head.startswith(b"solid"):
        raise ValueError(f"{path.name}: not an STL file (the size does not match its triangle count and it is not text)")
    values = []
    for line in data.decode("ascii", errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            try:
                values.append((float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                raise ValueError(f"{path.name}: bad vertex line '{line.strip()}'") from None
    if not values or len(values) % 3:
        raise ValueError(f"{path.name}: text STL with {len(values)} vertices, expected a multiple of 3 and at least 3")
    return _finite(np.array(values, dtype=np.float32).reshape(-1, 3, 3), path)


def _finite(tris: np.ndarray, path: Path) -> np.ndarray:
    if len(tris) == 0:
        raise ValueError(f"{path.name}: the STL has no triangles")
    if not np.all(np.isfinite(tris)):
        raise ValueError(f"{path.name}: the STL has a vertex that is not a finite number")
    return tris


def weld(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge equal vertices. Returns (vertices n x 3 float32, faces m x 3 uint32).

    Triangles that use the same vertex twice are dropped.
    """
    pts = np.ascontiguousarray(np.asarray(tris, dtype=np.float32).reshape(-1, 3))
    pts = pts + np.float32(0.0)                    # -0.0 becomes 0.0 so equal points compare equal as bytes
    keys = pts.view(np.dtype((np.void, 12))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    verts = pts[first]
    faces = inverse.reshape(-1, 3).astype(np.uint32)
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return verts, faces[good]


def crease(verts: np.ndarray, faces: np.ndarray, angle: float = 32.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth normals, except across edges sharper than angle (deg). Returns (vertices, faces, normals);
    a vertex on a sharp edge appears once per side."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces).astype(np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    big = np.cross(b - a, c - a)                                  # length: twice the area
    unit = big / np.maximum(np.linalg.norm(big, axis=1, keepdims=True), 1e-30)
    corner = f.ravel()
    face = np.repeat(np.arange(len(f)), 3)
    order = np.argsort(corner, kind="stable")
    count = np.bincount(corner, minlength=len(v))
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    # every corner against every other corner at the same vertex
    n = count[corner]
    left = np.repeat(np.arange(len(corner)), n)
    step = np.arange(len(left)) - np.repeat(np.concatenate([[0], np.cumsum(n)[:-1]]), n)
    right = order[start[corner[left]] + step]
    near = np.einsum("ij,ij->i", unit[face[left]], unit[face[right]]) >= np.cos(np.radians(angle))
    left, right = left[near], right[near]
    nrm = np.column_stack([np.bincount(left, weights=big[face[right], k], minlength=len(corner)) for k in range(3)])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    key = np.column_stack([corner, np.rint(nrm * 512).astype(np.int64)])
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return np.asarray(verts, dtype=np.float32)[corner[first]], inverse.reshape(-1, 3).astype(np.uint32), nrm[first].astype(np.float32)


def _rgb(color: str) -> list[float]:
    c = color.lstrip("#")
    if len(c) != 6:
        raise ValueError(f"colour '{color}' is not #rrggbb")
    srgb = [int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    # glTF base colours are linear
    return [round(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4, 6) for v in srgb]


def write_glb(path: str | Path, verts: np.ndarray, faces: np.ndarray, *, color: str = "#808080",
              metallic: float = 0.0, roughness: float = 0.7, name: str = "mesh",
              normals: np.ndarray | None = None) -> int:
    """Write one mesh as a GLB file and return its size in bytes. verts are in the file's units as given."""
    verts = np.ascontiguousarray(verts, dtype="<f4").reshape(-1, 3)
    faces = np.asarray(faces).reshape(-1, 3)
    if len(verts) == 0 or len(faces) == 0:
        raise ValueError(f"{name}: nothing to write (no vertices or no triangles)")
    if faces.min() < 0 or faces.max() >= len(verts):
        raise ValueError(f"{name}: a triangle refers to a vertex that does not exist")
    small = len(verts) <= 65535               # 65535 itself is kept free (primitive restart value)
    idx = np.ascontiguousarray(faces.ravel(), dtype="<u2" if small else "<u4")
    idx_bytes = idx.tobytes()
    idx_bytes += b"\x00" * (-len(idx_bytes) % 4)
    pos_bytes = verts.tobytes()
    gltf = {
        "asset": {"version": "2.0", "generator": "kinetica.tools.glb"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 1}, "indices": 0, "material": 0, "mode": 4}]}],
        "materials": [{"name": name, "doubleSided": False,
                       "pbrMetallicRoughness": {"baseColorFactor": _rgb(color) + [1.0],
                                                "metallicFactor": float(metallic), "roughnessFactor": float(roughness)}}],
        "accessors": [
            {"bufferView": 0, "componentType": _USHORT if small else _UINT, "count": int(idx.size), "type": "SCALAR"},
            {"bufferView": 1, "componentType": _FLOAT, "count": int(len(verts)), "type": "VEC3",
             "min": [float(v) for v in verts.min(axis=0)], "max": [float(v) for v in verts.max(axis=0)]},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": int(idx.nbytes), "target": _ELEMENT_ARRAY_BUFFER},
            {"buffer": 0, "byteOffset": len(idx_bytes), "byteLength": len(pos_bytes), "target": _ARRAY_BUFFER},
        ],
        "buffers": [{"byteLength": len(idx_bytes) + len(pos_bytes)}],
    }
    nrm_bytes = b""
    if normals is not None:
        nrm_bytes = np.ascontiguousarray(normals, dtype="<f4").tobytes()
        if len(nrm_bytes) != len(pos_bytes):
            raise ValueError(f"{name}: one normal per vertex is needed")
        gltf["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = 2
        gltf["accessors"].append({"bufferView": 2, "componentType": _FLOAT, "count": int(len(verts)), "type": "VEC3"})
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(idx_bytes) + len(pos_bytes), "byteLength": len(nrm_bytes),
                                    "target": _ARRAY_BUFFER})
        gltf["buffers"][0]["byteLength"] += len(nrm_bytes)
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    body = idx_bytes + pos_bytes + nrm_bytes
    total = 12 + 8 + len(js) + 8 + len(body)
    out = b"".join([struct.pack("<III", _GLB_MAGIC, 2, total),
                    struct.pack("<II", len(js), _CHUNK_JSON), js,
                    struct.pack("<II", len(body), _CHUNK_BIN), body])
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(out)
    tmp.replace(path)
    return total


def read_glb(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read back a GLB written by write_glb: (vertices, faces, the glTF JSON). Used by the tests."""
    data = Path(path).read_bytes()
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC or version != 2 or total != len(data):
        raise ValueError(f"{Path(path).name}: not a GLB version 2 file")
    n_json, kind = struct.unpack_from("<II", data, 12)
    if kind != _CHUNK_JSON:
        raise ValueError(f"{Path(path).name}: the first chunk is not JSON")
    gltf = json.loads(data[20:20 + n_json])
    n_bin, kind = struct.unpack_from("<II", data, 20 + n_json)
    if kind != _CHUNK_BIN:
        raise ValueError(f"{Path(path).name}: the second chunk is not binary")
    blob = data[28 + n_json:28 + n_json + n_bin]
    prim = gltf["meshes"][0]["primitives"][0]

    def accessor(i: int) -> np.ndarray:
        a = gltf["accessors"][i]
        view = gltf["bufferViews"][a["bufferView"]]
        dtype = {_FLOAT: "<f4", _USHORT: "<u2", _UINT: "<u4"}[a["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        arr = np.frombuffer(blob, dtype=dtype, count=a["count"] * width, offset=view.get("byteOffset", 0))
        return arr.reshape(-1, width) if width > 1 else arr

    verts = accessor(prim["attributes"]["POSITION"])
    faces = accessor(prim["indices"]).reshape(-1, 3)
    return verts, faces, gltf
