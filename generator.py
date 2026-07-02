from __future__ import annotations

import hashlib
import io
import urllib.request
from dataclasses import dataclass

import numpy as np
from PIL import Image

USER_AGENT = "gen404-model-v4/1.0"


@dataclass(frozen=True)
class ReliefPlan:
    tiles: tuple[tuple[float, float, float, float, str], ...]
    back_color: str
    rail_color: str
    tilt: float


def _digest(*parts: object) -> int:
    return int(hashlib.sha256("::".join(map(str, parts)).encode("utf-8")).hexdigest()[:14], 16)


def _rgb_hex(rgb: np.ndarray) -> str:
    channels = [max(0, min(255, int(v))) for v in rgb]
    return f"0x{channels[0]:02x}{channels[1]:02x}{channels[2]:02x}"


def _image_from_url(url: str) -> Image.Image:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=18) as response:
        data = response.read(6 * 1024 * 1024)
    return Image.open(io.BytesIO(data)).convert("RGB")


def _synthetic(stem: str, seed: int) -> ReliefPlan:
    tiles: list[tuple[float, float, float, float, str]] = []
    for y in range(7):
        for x in range(7):
            value = _digest(stem, seed, x, y)
            if value % 11 < 5:
                color = f"0x{(value >> 16) & 255:02x}{(value >> 8) & 255:02x}{value & 255:02x}"
                tiles.append(((x - 3) * 0.11, (3 - y) * 0.11, 0.04 + (value % 70) / 500, 0.055, color))
    return ReliefPlan(tuple(tiles[:28]), "0x24272e", "0xd0d6df", -0.16)


def plan(stem: str, image_url: str, seed: int) -> ReliefPlan:
    try:
        image = _image_from_url(image_url)
    except Exception:
        return _synthetic(stem, seed)

    sample = image.resize((10, 10), Image.Resampling.BILINEAR)
    arr = np.asarray(sample, dtype=np.float32)
    luma = (arr[:, :, 0] * 0.2126 + arr[:, :, 1] * 0.7152 + arr[:, :, 2] * 0.0722) / 255.0
    dy, dx = np.gradient(luma)
    score = np.abs(dx) * 0.7 + np.abs(dy) * 0.7 + np.abs(luma - float(np.mean(luma))) * 0.8
    cutoff = float(np.quantile(score, 0.56))
    tiles: list[tuple[float, float, float, float, str]] = []
    for y in range(10):
        for x in range(10):
            if score[y, x] < cutoff:
                continue
            h = 0.035 + min(0.14, float(score[y, x]) * 0.24)
            s = 0.038 + min(0.022, h * 0.12)
            tiles.append(((x - 4.5) * 0.085, (4.5 - y) * 0.085, h, s, _rgb_hex(arr[y, x])))
    tiles.sort(key=lambda item: item[2], reverse=True)
    flat = arr.reshape(-1, 3)
    return ReliefPlan(
        tiles=tuple(tiles[:38]),
        back_color=_rgb_hex(np.percentile(flat, 18, axis=0)),
        rail_color=_rgb_hex(np.percentile(flat, 84, axis=0)),
        tilt=-0.12 - (_digest(stem, seed) % 9) / 100,
    )


def build_module(stem: str, image_url: str, seed: int) -> str:
    relief = plan(stem, image_url, seed)
    tile_lines = [
        f"  addTile({x:.4f}, {y:.4f}, {h:.4f}, {s:.4f}, {color});"
        for x, y, h, s, color in relief.tiles
    ]
    body = "\n".join(tile_lines) or "  addTile(0, 0, 0.09, 0.12, 0xbfc7d5);"
    return f"""export default function generate(THREE) {{
  const root = new THREE.Group();
  const backMat = new THREE.MeshStandardMaterial({{ color: {relief.back_color}, roughness: 0.88, metalness: 0.00 }});
  const railMat = new THREE.MeshStandardMaterial({{ color: {relief.rail_color}, roughness: 0.58, metalness: 0.02 }});
  const slab = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.92, 0.028), backMat);
  slab.position.z = -0.06;
  root.add(slab);

  function addTile(x, y, z, s, color) {{
    const mat = new THREE.MeshStandardMaterial({{ color, roughness: 0.66, metalness: 0.01 }});
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(s, s, z), mat);
    mesh.position.set(x, y, z * 0.5 - 0.044);
    root.add(mesh);
  }}

{body}

  const railH = new THREE.BoxGeometry(0.96, 0.026, 0.038);
  const railV = new THREE.BoxGeometry(0.026, 0.96, 0.038);
  for (const side of [-1, 1]) {{
    const h = new THREE.Mesh(railH, railMat);
    h.position.y = side * 0.455;
    root.add(h);
    const v = new THREE.Mesh(railV, railMat);
    v.position.x = side * 0.455;
    root.add(v);
  }}
  root.rotation.x = {relief.tilt:.4f};
  return root;
}}
"""
