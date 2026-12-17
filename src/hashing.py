"""File hashing for duplicate detection.

* SHA-256 of the raw bytes finds exact duplicate files.
* A difference hash (dHash) finds visually near-identical images: the image is
  shrunk to (size+1) x size grayscale pixels and each bit records whether a pixel
  is brighter than its right neighbour. Similar images give hashes that differ in
  few bits (small Hamming distance). It cannot detect the same leaf photographed
  from a different angle, position or lighting.
"""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(img, size=16):
    """Return the dHash of a PIL image as a 1-D uint64 array of size*size/64 words."""
    g = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = np.asarray(g, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return np.packbits(bits).view(">u8").astype(np.uint64)


def describe_image(path, size=16):
    """Hash one image file and record basic properties."""
    path = Path(path)
    with Image.open(path) as img:
        width, height = img.size
        mode = img.mode
        h = dhash(img, size)
    return {
        "sha256": sha256_file(path),
        "width": width,
        "height": height,
        "mode": mode,
        "dhash": "".join(f"{w:016x}" for w in h),
    }


def dhash_from_hex(hex_strings):
    """Convert hex dHash strings back into an (N, words) uint64 matrix."""
    words = len(hex_strings[0]) // 16
    out = np.empty((len(hex_strings), words), dtype=np.uint64)
    for i, s in enumerate(hex_strings):
        for w in range(words):
            out[i, w] = int(s[w * 16:(w + 1) * 16], 16)
    return out


def near_pairs(H, max_distance, chunk=256):
    """All pairs (i, j, distance) with i < j and Hamming distance <= max_distance.

    Also returns each image's nearest-neighbour distance (for choosing a threshold).
    """
    n = len(H)
    nn = np.full(n, 10**6, dtype=np.int32)
    pairs = []
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        d = np.bitwise_count(H[i0:i1, None, :] ^ H[None, :, :]).sum(axis=-1, dtype=np.int32)
        rows = np.arange(i1 - i0)
        d[rows, rows + i0] = 10**6  # ignore self
        nn[i0:i1] = d.min(axis=1)
        r, c = np.nonzero(d <= max_distance)
        keep = c > r + i0
        for a, b in zip(r[keep], c[keep]):
            pairs.append((int(a + i0), int(b), int(d[a, b])))
    return pairs, nn
