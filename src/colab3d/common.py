import hashlib
import json
import os
import tempfile
from pathlib import Path


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_glb(path: Path) -> None:
    length = path.stat().st_size
    with path.open("rb") as stream:
        header = stream.read(12)
        if header != b"glTF\x02\x00\x00\x00" + length.to_bytes(4, "little"):
            raise ValueError("Invalid GLB header.")
        chunk = stream.read(8)
        size = int.from_bytes(chunk[:4], "little")
        if chunk[4:] != b"JSON" or size % 4 or size > min(length - 20, 32 * 1024**2):
            raise ValueError("Invalid GLB JSON chunk.")
        model = json.loads(stream.read(size))
        while stream.tell() < length:
            offset = stream.tell()
            chunk = stream.read(8)
            size = int.from_bytes(chunk[:4], "little")
            if len(chunk) != 8 or size % 4 or offset + 8 + size > length:
                raise ValueError("Incomplete GLB chunk.")
            stream.seek(size, os.SEEK_CUR)
    if not isinstance(model, dict) or not isinstance(model.get("meshes"), list):
        raise ValueError("Invalid GLB mesh list.")
    if not any(isinstance(mesh, dict) and isinstance(mesh.get("primitives"), list)
               and any(isinstance(primitive, dict) and isinstance(primitive.get("attributes"), dict)
                       and "POSITION" in primitive["attributes"] for primitive in mesh["primitives"])
               for mesh in model["meshes"]):
        raise ValueError("GLB contains no mesh.")
    for kind in ("buffers", "images"):
        entries = model.get(kind, [])
        if not isinstance(entries, list):
            raise ValueError("Invalid GLB resource list.")
        for entry in entries:
            if not isinstance(entry, dict) or ("uri" in entry and
                    (not isinstance(entry["uri"], str) or not entry["uri"].startswith("data:"))):
                raise ValueError("GLB must be self-contained.")
