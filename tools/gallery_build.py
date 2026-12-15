#!/usr/bin/env python3
r"""Process the gallery's photos and their single-image 3DGS reconstructions.

    pixi exec -s python=3.11 -s numpy -s pillow -s scipy -s py-opencv -- \
        python tools/gallery_build.py [NAME ...] [--check] [--status] [--force] [--places]

Each object has its own folder under gallery/single_img_to_3d/, holding the photo that was
given to the reconstruction and the reconstruction itself:

    input.jpeg       the photo (kept out of git: it carries GPS)
    *.spz            the 3D Gaussian splat, in the reconstruction's camera frame

The script writes, into the same folder:

    gallery.json     capture date, city and country, the fitted view, and hashes of the
                     inputs: a folder whose inputs match its gallery.json is skipped
    photo-800.jpg    web copies of the photo, upright and without metadata
    photo-1600.jpg
    fit-check.jpg    with --check: the photo blended with the fitted render (kept out of git)

and then rewrites gallery/manifest.json, the list that gallery.html loads.

gallery.json may hold an "overrides" object, which reprocessing keeps:

    "overrides": {"place": "Helsingør, Denmark"}    caption place instead of the GPS lookup
    "overrides": {"hidden": true}                   leave the object out of the gallery
    "overrides": {"view": {"pivot": [0, 0, 0.1]}}   replace parts of the fitted view

The fitted view (see js/gallery.js): the splat's input camera sits at (D, 0, 0) looking at
the origin, with +z up and +y right.  D, the focal length f (in photo heights) and the
principal point (cx, cy) come from rendering the splat's +x view (nearest splat per pixel)
and maximising masked normalised cross-correlation (ncc) with the photo over a 2D similarity
and a sweep of D.  "up" is gravity in splat coordinates, from the accelerometer reading in
Apple's MakerNote (+z without it); "pivot" is the centre of the object.
"""
import argparse
import concurrent.futures
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import re
import struct
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageOps
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

COLLECTION = "gallery/single_img_to_3d"
MANIFEST = "gallery/manifest.json"
RECORD = "gallery.json"
WEB_SIZES = (1600, 800)  # long edge of the exported photos
OUTPUTS = {f"photo-{s}.jpg" for s in WEB_SIZES} | {"fit-check.jpg"}
FIT_H = 600              # photo height used for fitting
R = 400                  # canonical render size (pixels)
K = R / 2 / 1.1          # canonical pixels per unit at the origin's depth
D_SWEEP = (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8.5, 10, 13, 16)
D0 = 3.5                 # where the reconstructions' input camera usually sits
FLAT = 0.02              # contrast floor of the coarse search (photo values 0..1)
EDGE_WEIGHT = 1.0        # silhouette edges against colour correlation, see objective()
WEAK_FIT = 0.6           # fit_score() below which the alignment deserves a look
SH_C0 = 0.28209479177387814

NOMINATIM = "https://nominatim.openstreetmap.org/reverse"
USER_AGENT = "rick-chang.github.io gallery tool"
PLACE_KEYS = ("city", "town", "village", "hamlet", "municipality", "county", "state")
PLACE_SUFFIXES = (" Township", " Municipality", " kommun", " Village")


# ----------------------------------------------------------------------------- splat

def read_spz(path):
    """Centres, opacities and base colours of a Niantic .spz file (v1-v3)."""
    raw = gzip.decompress(Path(path).read_bytes())
    magic, version, n, _sh, frac_bits, _flags, _ = struct.unpack_from("<IIIBBBB", raw, 0)
    if magic != 0x5053474E:
        raise ValueError(f"{path}: not an SPZ file")
    off = 16
    if version == 1:
        pos = np.frombuffer(raw, np.float16, n * 3, off).astype(np.float32).reshape(n, 3)
        off += n * 6
    else:
        b = np.frombuffer(raw, np.uint8, n * 9, off).reshape(n, 3, 3).astype(np.int32)
        v = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
        v = np.where(v & 0x800000, v - (1 << 24), v)
        pos = v.astype(np.float32) / (1 << frac_bits)
        off += n * 9
    alpha = np.frombuffer(raw, np.uint8, n, off).astype(np.float32) / 255.0
    off += n
    col = np.frombuffer(raw, np.uint8, n * 3, off).reshape(n, 3).astype(np.float32)
    rgb = np.clip(0.5 + SH_C0 * (col / 255.0 - 0.5) / 0.15, 0, 1)
    return pos, alpha, rgb


# ----------------------------------------------------------------------------- photo

def apple_acceleration(exif_ifd):
    """AccelerationVector from an Apple MakerNote (gravity, CoreMotion device axes)."""
    mn = exif_ifd.get(0x927C)
    if not isinstance(mn, (bytes, bytearray)) or not mn.startswith(b"Apple iOS\0"):
        return None
    endian = ">" if mn[12:14] == b"MM" else "<"
    (count,) = struct.unpack_from(endian + "H", mn, 14)
    for i in range(count):
        tag, typ, n, val = struct.unpack_from(endian + "HHI4s", mn, 16 + i * 12)
        if tag == 0x0008 and typ == 10 and n == 3:
            (ptr,) = struct.unpack(endian + "I", val)
            r = struct.unpack_from(endian + "6i", mn, ptr)
            return [r[0] / r[1], r[2] / r[3], r[4] / r[5]]
    return None


def world_up(acc, orientation):
    """Gravity up in splat coordinates (+x toward the camera, +y right, +z up)."""
    # Photo right/up expressed in CoreMotion axes (x right and y top of the screen,
    # z out of the screen); the back camera looks along -z.
    axes = {1: ((0, -1, 0), (1, 0, 0)), 3: ((0, 1, 0), (-1, 0, 0)),
            6: ((1, 0, 0), (0, 1, 0)), 8: ((-1, 0, 0), (0, -1, 0))}
    if acc is None or orientation not in axes:
        return None
    up = -np.asarray(acc, float)  # the accelerometer reports gravity (down)
    right, top = (np.asarray(a, float) for a in axes[orientation])
    v = np.array([up[2], up @ right, up @ top])  # (toward camera, right, up)
    return (v / np.linalg.norm(v)).tolist()


def read_photo_meta(path):
    im = Image.open(path)
    exif = im.getexif()
    sub = exif.get_ifd(ExifTags.IFD.Exif)
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    meta = {"captured": None, "gps": None, "up": None}
    when = sub.get(0x9003) or exif.get(0x0132)
    if when:
        t = dt.datetime.strptime(str(when).strip("\0 "), "%Y:%m:%d %H:%M:%S")
        offset = str(sub.get(0x9011, "")).strip("\0 ")
        meta["captured"] = {"datetime": t.isoformat() + (offset if len(offset) == 6 else ""),
                            "date": t.date().isoformat(), "text": f"{t:%B} {t.day}, {t.year}"}
    if 2 in gps and 4 in gps:
        def deg(v, ref):
            d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
            return -d if ref in ("S", "W") else d
        meta["gps"] = (deg(gps[2], gps.get(1)), deg(gps[4], gps.get(3)))
    if "front" not in str(sub.get(0xA434, "")).lower():
        meta["up"] = world_up(apple_acceleration(sub), exif.get(0x0112, 1))
    icc = im.info.get("icc_profile")
    meta["icc"] = icc
    desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))) if icc else ""
    meta["color_space"] = "display-p3" if "P3" in desc else "srgb"
    return meta


def export_photos(path, out_dir, icc):
    """Upright, metadata-free JPEGs (the colour profile is kept)."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    written = []
    for long_edge in WEB_SIZES:
        sc = min(1.0, long_edge / max(im.size))
        size = (round(im.width * sc), round(im.height * sc))
        out = out_dir / f"photo-{long_edge}.jpg"
        im.resize(size, Image.LANCZOS).save(out, "JPEG", quality=84, optimize=True, progressive=True,
                                             subsampling="4:2:0", icc_profile=icc)
        written.append((out, size))
    return im, written


_last_lookup = 0.0


def geocode(lat, lon):
    """City and country of a position, from OpenStreetMap Nominatim (English names)."""
    global _last_lookup
    time.sleep(max(0.0, _last_lookup + 1.1 - time.monotonic()))  # Nominatim allows 1 request/s
    q = urllib.parse.urlencode(dict(format="jsonv2", lat=f"{lat:.6f}", lon=f"{lon:.6f}", zoom=18,
                                    addressdetails=1, **{"accept-language": "en"}))
    req = urllib.request.Request(f"{NOMINATIM}?{q}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            a = json.load(r).get("address", {})
    finally:
        _last_lookup = time.monotonic()
    city = next((a[k] for k in PLACE_KEYS if a.get(k)), "")
    for suffix in PLACE_SUFFIXES:
        if city.endswith(suffix):
            city = city[:-len(suffix)]
    country = a.get("country", "")
    return {"city": city, "country": country, "text": ", ".join(x for x in (city, country) if x)}


# ----------------------------------------------------------------------------- fitting

def canonical_view(pos, rgb, D):
    """Nearest-splat render of the +x view, with hole filling and an eroded mask."""
    depth = D - pos[:, 0]
    f = K * D
    ui = np.floor(R / 2 + f * pos[:, 1] / depth).astype(np.int64)
    vi = np.floor(R / 2 - f * pos[:, 2] / depth).astype(np.int64)
    ok = (ui >= 0) & (ui < R) & (vi >= 0) & (vi < R) & (depth > 0)
    lin, dep, col = vi[ok] * R + ui[ok], depth[ok], rgb[ok]
    order = np.lexsort((dep, lin))
    first = np.ones(len(order), bool)
    first[1:] = lin[order][1:] != lin[order][:-1]
    sel = order[first]
    img = np.zeros((R * R, 3), np.float32)
    hit = np.zeros(R * R, np.float32)
    img[lin[sel]], hit[lin[sel]] = col[sel], 1.0
    img, hit = img.reshape(R, R, 3), hit.reshape(R, R)
    num, den = cv2.blur(img * hit[..., None], (3, 3)), cv2.blur(hit, (3, 3))
    img = np.where(den[..., None] > 0, num / np.maximum(den[..., None], 1e-6), 0).astype(np.float32)
    cover = cv2.morphologyEx((den > 0.2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return img, cv2.erode(cover, np.ones((5, 5), np.uint8))


def correlate(img, kernel):
    """Valid cross-correlation: one value per kernel position fully inside img."""
    out = cv2.filter2D(img, cv2.CV_64F, kernel, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    return out[:img.shape[0] - kernel.shape[0] + 1, :img.shape[1] - kernel.shape[1] + 1]


def masked_ncc_map(photo, t, m):
    """Masked normalised cross-correlation of template t at every position in photo.

    Computed in double precision, and with a floor on the photo's contrast under the
    mask: OpenCV's masked TM_CCOEFF_NORMED scores flat patches (a white wall, the sky)
    near or above 1, which pulls the search there."""
    n = m.sum()
    num = var_t = var_p = 0.0
    for c in range(3):
        tz = (t[..., c] - (t[..., c] * m).sum() / n) * m
        p = photo[..., c].astype(np.float64)
        num = num + correlate(p, tz)
        var_t += (tz * tz).sum()
        s1, s2 = correlate(p, m), correlate(p * p, m)
        var_p = var_p + np.maximum(s2 - s1 * s1 / n, 0)
    return num / np.sqrt(var_t * (var_p + 3 * n * FLAT ** 2))


def coarse_candidates(photo, tmpl, mask, keep=6):
    """Scale and position candidates, best first, from masked template matching plus
    edges along the outline (see objective())."""
    edges = photo_edges(photo)
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    t, m = tmpl[y0:y1, x0:x1].astype(np.float64), mask[y0:y1, x0:x1].astype(np.float64)
    found = []
    for s in np.exp(np.linspace(np.log(0.25), np.log(3.5), 48)):
        tw, th = round(t.shape[1] * s), round(t.shape[0] * s)
        if min(tw, th) < 8 or tw >= photo.shape[1] or th >= photo.shape[0]:
            continue
        ts = cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        ms = (cv2.resize(m, (tw, th)) > 0.99).astype(np.float64)
        res = masked_ncc_map(photo, ts, ms)
        rim = np.zeros_like(ms)
        contours, _ = cv2.findContours(cv2.dilate(ms.astype(np.uint8), np.ones((3, 3), np.uint8)),
                                       cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            if len(c) >= 8:
                rim[c[:, 0, 1], c[:, 0, 0]] = 1
        if rim.sum():
            res = res + EDGE_WEIGHT * edge_term(correlate(edges, rim / rim.sum()))
        sx, sy = tw / t.shape[1], th / t.shape[0]
        for _ in range(3):  # the best few places at this scale
            _, mx, _, (lx, ly) = cv2.minMaxLoc(res)
            if mx <= -1:
                break
            found.append((mx, (sx + sy) / 2, lx + (R / 2 - x0) * sx, ly + (R / 2 - y0) * sy, max(tw, th)))
            res[max(0, ly - th // 4):ly + th // 4 + 1, max(0, lx - tw // 4):lx + tw // 4 + 1] = -2
    found.sort(key=lambda c: -c[0])
    picked = []
    for c in found:  # drop near-duplicates of a better candidate
        if all(abs(np.log(c[1] / p[1])) > 0.15 or np.hypot(c[2] - p[2], c[3] - p[3]) > 0.15 * p[4]
               for p in picked):
            picked.append(c)
        if len(picked) == keep:
            break
    return [(s, px, py) for _, s, px, py, _ in picked]


def ncc(photo, tmpl, mask, s, px, py):
    ys, xs = np.nonzero(mask)
    X = px + s * (xs + 0.5 - R / 2) - 0.5
    Y = py + s * (ys + 0.5 - R / 2) - 0.5
    a = tmpl[ys, xs]
    b = np.stack([map_coordinates(photo[..., c], [Y, X], order=1, mode="nearest") for c in range(3)], -1)
    a, b = a - a.mean(0), b - b.mean(0)
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def photo_edges(photo):
    """Gradient magnitude of the photo, scaled to 1 on average."""
    g = cv2.GaussianBlur(photo, (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt((gx * gx + gy * gy).sum(axis=2))
    return mag / (mag.mean() + 1e-6)


def outline(mask):
    """Points along a canonical mask's silhouette, holes included."""
    cover = cv2.dilate(mask, np.ones((5, 5), np.uint8))  # undo the erosion of canonical_view
    contours, _ = cv2.findContours(cover, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    pts = [c[:, 0, :] for c in contours if len(c) >= 20]
    if not pts:
        return np.zeros((0, 2), np.float32)
    pts = np.concatenate(pts).astype(np.float32)
    return pts[::len(pts) // 3000 + 1]


def edge_match(edges, pts, s, px, py):
    """How strongly the photo has edges along the silhouette: about 1 by chance, more on target."""
    if not len(pts):
        return 0.0
    X = px + s * (pts[:, 0] + 0.5 - R / 2) - 0.5
    Y = py + s * (pts[:, 1] + 0.5 - R / 2) - 0.5
    return float(map_coordinates(edges, [Y, X], order=1, mode="constant", cval=0).mean())


def edge_term(e):
    """0 for edges at chance level, approaching 1 for a crisp outline; saturates, so one
    strong coincidental edge cannot outweigh the colours."""
    return np.clip(1 - 1 / np.maximum(e, 0.5), -1, 1)


def view_at(pos, rgb, D):
    tmpl, mask = canonical_view(pos, rgb, D)
    return tmpl, mask, outline(mask)


def objective(photo, edges, view, s, px, py):
    """Colour correlation inside the silhouette, plus edges along it.

    Colour alone cannot place a plain object (a black statue, a white sculpture against
    clouds): its inside matches many places about equally.  Its outline still sits on the
    photo's edges only where it belongs."""
    tmpl, mask, pts = view
    return ncc(photo, tmpl, mask, s, px, py) + EDGE_WEIGHT * edge_term(edge_match(edges, pts, s, px, py))


def refine(photo, edges, view, init):
    s, px, py = init
    simplex = np.array([[s, px, py], [s * 1.01, px, py], [s, px + 1, py], [s, px, py + 1]])
    r = minimize(lambda p: -objective(photo, edges, view, *p), init, method="Nelder-Mead",
                 options=dict(xatol=1e-3, fatol=1e-7, initial_simplex=simplex))
    return -r.fun, tuple(r.x)


def fit_score(view):
    """The objective of a stored view on a 0..1 scale (as averaged colour and outline terms)."""
    return (view["ncc"] + float(edge_term(view.get("edges", 1.0)))) / 2


def fit_photo(upright, h):
    w = round(upright.width * h / upright.height)
    return np.asarray(upright.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255.0


def fit_view(upright, pos, rgb):
    photo, coarse = fit_photo(upright, FIT_H), fit_photo(upright, FIT_H // 2)
    edges = photo_edges(photo)
    # where the object is: the best of the coarse candidates, refined at the usual distance
    view = view_at(pos, rgb, D0)
    start = None
    for s, px, py in coarse_candidates(coarse, view[0], view[1]):
        cand = refine(photo, edges, view, (s * 2, px * 2, py * 2))
        if start is None or cand[0] > start[0]:
            start = cand
    # how far: sweep the distance outward from there
    scores = {D0: start}
    for sweep in (sorted((d for d in D_SWEEP if d < D0), reverse=True), sorted(d for d in D_SWEEP if d > D0)):
        init = start[1]
        for D in sweep:
            scores[D] = refine(photo, edges, view_at(pos, rgb, D), init)
            init = scores[D][1]
    Ds = sorted(scores)
    goal = [scores[d][0] for d in Ds]
    i = int(np.argmax(goal))
    best_D, (best_goal, sol) = Ds[i], scores[Ds[i]]
    if 0 < i < len(Ds) - 1:  # parabola through the neighbours, in log D
        x = np.log(Ds[i - 1:i + 2])
        a, b, _ = np.polyfit(x, goal[i - 1:i + 2], 2)
        if a < 0:
            D = float(np.exp(np.clip(-b / (2 * a), x[0], x[2])))
            sc, so = refine(photo, edges, view_at(pos, rgb, D), sol)
            if sc > best_goal:
                best_D, sol = D, so
    s, px, py = sol
    tmpl, mask, pts = view_at(pos, rgb, best_D)
    H, W = photo.shape[:2]
    return dict(distance=best_D, focal=s * K * best_D / H, center=[px / W, py / H],
                ncc=ncc(photo, tmpl, mask, s, px, py), edges=edge_match(edges, pts, s, px, py),
                edge=i in (0, len(Ds) - 1), curve={d: round(scores[d][0], 4) for d in Ds})


def object_pivot(pos):
    return ((np.percentile(pos, 0.5, axis=0) + np.percentile(pos, 99.5, axis=0)) / 2).tolist()


def fit_check(upright, pos, rgb, view, out):
    """The photo with the fitted render blended in where it has splats, as the fit saw it."""
    photo = fit_photo(upright, FIT_H)
    H, W = photo.shape[:2]
    D = view["distance"]
    s = view["focal"] * H / (K * D)
    t = s * (0.5 - R / 2) - 0.5
    M = np.float32([[s, 0, view["center"][0] * W + t], [0, s, view["center"][1] * H + t]])
    tmpl, mask = canonical_view(pos, rgb, D)
    render = cv2.warpAffine(tmpl, M, (W, H), flags=cv2.INTER_LINEAR)
    cover = cv2.warpAffine(mask.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR) > 0.5
    img = np.where(cover[..., None], 0.5 * photo + 0.5 * render, 0.35 * photo)
    img = np.ascontiguousarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    contours, _ = cv2.findContours(cover.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"fit {fit_score(view):.2f}  (ncc {view['ncc']:.2f}, edges {view.get('edges', 0):.1f})",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    Image.fromarray(img).save(out, "JPEG", quality=85)


# ----------------------------------------------------------------------------- one object

def process(folder, photo_name, splat_name, check):
    """Web photos and fitted view of one object (runs in a worker process)."""
    cv2.setNumThreads(1)
    folder = Path(folder)
    meta = read_photo_meta(folder / photo_name)
    upright, written = export_photos(folder / photo_name, folder, meta["icc"])
    pos, alpha, rgb = read_spz(folder / splat_name)
    keep = alpha > 0.5
    view = fit_view(upright, pos[keep], rgb[keep])
    view["pivot"] = object_pivot(pos[keep])
    view["up"] = meta["up"] or [0.0, 0.0, 1.0]
    if check:
        fit_check(upright, pos[keep], rgb[keep], view, folder / "fit-check.jpg")
    (_, (w, h)), _ = written
    return {
        "photo": {"width": w, "height": h, "files": {str(s): f"photo-{s}.jpg" for s in WEB_SIZES},
                  "color_space": meta["color_space"]},
        "captured": meta["captured"],
        "view": view,
        "gps": meta["gps"],
        "has_up": meta["up"] is not None,
    }


def check_only(folder, photo_name, splat_name, view):
    """fit-check.jpg for an object processed earlier, from its stored view."""
    cv2.setNumThreads(1)
    folder = Path(folder)
    upright = ImageOps.exif_transpose(Image.open(folder / photo_name)).convert("RGB")
    pos, alpha, rgb = read_spz(folder / splat_name)
    keep = alpha > 0.5
    fit_check(upright, pos[keep], rgb[keep], view, folder / "fit-check.jpg")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def survey(folder):
    """What a folder holds and whether its gallery.json is up to date."""
    row = {"name": folder.name, "folder": folder, "photo": None, "splat": None, "old": None, "notes": []}
    photos = sorted(p for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg") and p.name not in OUTPUTS)
    splats = sorted(folder.glob("*.spz"))
    if (folder / RECORD).exists():
        row["old"] = json.loads((folder / RECORD).read_text())
    if len(photos) > 1 or len(splats) > 1:
        row["state"] = "ambiguous"
        row["notes"].append("expected one photo and one .spz")
        return row
    row["photo"] = photos[0] if photos else None
    row["splat"] = splats[0] if splats else None
    if not re.fullmatch(r"[a-z0-9_-]+", folder.name):
        row["notes"].append("folder name should use a-z, 0-9, _ and - only")
    if not (row["photo"] and row["splat"]):
        # an object processed elsewhere: the original photo stays out of git
        row["state"] = "processed" if row["old"] else "incomplete"
        if not row["old"]:
            row["notes"].append("needs " + " and ".join(x for x, ok in (("a photo", row["photo"]),
                                                                         ("an .spz", row["splat"])) if not ok))
        return row
    row["hashes"] = {"photo_sha256": sha256(row["photo"]), "splat_sha256": sha256(row["splat"])}
    src = (row["old"] or {}).get("source", {})
    if not row["old"]:
        row["state"] = "new"
    elif all(src.get(k) == v for k, v in row["hashes"].items()):
        row["state"] = "processed"
    else:
        row["state"] = "changed"
    return row


# ----------------------------------------------------------------------------- manifest

def manifest_item(name, rec):
    ov = rec.get("overrides") or {}
    captured = rec.get("captured") or {}
    view = {**rec["view"], **(ov.get("view") or {})}
    files = rec["photo"]["files"]
    return {
        "id": name,
        "dir": f"{COLLECTION}/{name}/",
        "photo": {"src": files["1600"], "small": files["800"],
                  "width": rec["photo"]["width"], "height": rec["photo"]["height"]},
        "splat": rec["source"]["splat"],
        "view": {k: view[k] for k in ("distance", "focal", "center", "pivot", "up")},
        "colorSpace": rec["photo"]["color_space"],
        "date": captured.get("date", ""),
        "dateText": captured.get("text", ""),
        "place": ov.get("place") or (rec.get("place") or {}).get("text", ""),
    }


def write_manifest(root, rows):
    items = [manifest_item(r["name"], r["old"]) for r in rows
             if r["old"] and not (r["old"].get("overrides") or {}).get("hidden")]
    items.sort(key=lambda it: (it["date"], it["id"]), reverse=True)
    body = ",\n".join("  " + json.dumps(it, ensure_ascii=False, separators=(",", ":")) for it in items)
    (root / MANIFEST).write_text('{"version":1,"items":[\n' + body + "\n]}\n", encoding="utf-8")
    return len(items)


def rounded(view):
    out = {"distance": round(view["distance"], 3), "focal": round(view["focal"], 4),
           "center": [round(x, 4) for x in view["center"]], "pivot": [round(x, 3) for x in view["pivot"]],
           "up": [round(x, 3) for x in view["up"]], "ncc": round(view["ncc"], 4), "edges": round(view["edges"], 2)}
    return out


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="object folders to consider (default: all of them)")
    ap.add_argument("--check", action="store_true", help="write fit-check.jpg into each folder")
    ap.add_argument("--status", action="store_true", help="only report what has been processed")
    ap.add_argument("--force", action="store_true", help="process again even if the inputs are unchanged")
    ap.add_argument("--places", action="store_true", help="look the places up again")
    ap.add_argument("--no-geocode", action="store_true", help="do not query OpenStreetMap Nominatim")
    ap.add_argument("--verbose", action="store_true", help="print each fit's score against distance")
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)),
                    help="objects fitted in parallel")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                    help="website root (default: the repository containing this script)")
    args = ap.parse_args()

    base = args.root / COLLECTION
    folders = sorted(p for p in base.iterdir() if p.is_dir())
    if args.names:
        unknown = set(args.names) - {p.name for p in folders}
        if unknown:
            sys.exit(f"no such folder under {COLLECTION}: {', '.join(sorted(unknown))}")
        folders = [p for p in folders if p.name in args.names]
    rows = [survey(p) for p in folders]
    every = [survey(p) for p in sorted(q for q in base.iterdir() if q.is_dir())] if args.names else rows

    if not args.status:
        runnable = [r for r in rows if r["photo"] and r["splat"] and r["state"] != "ambiguous"]
        todo = [r for r in runnable if r["state"] in ("new", "changed") or args.force]
        checks = [r for r in runnable if args.check and r not in todo and r["old"]]
        if todo:
            print(f"processing {len(todo)} object(s) with {args.jobs} worker(s) ...", file=sys.stderr)
        with concurrent.futures.ProcessPoolExecutor(args.jobs) as ex:
            jobs = {ex.submit(process, str(r["folder"]), r["photo"].name, r["splat"].name, args.check): r
                    for r in todo}
            jobs.update({ex.submit(check_only, str(r["folder"]), r["photo"].name, r["splat"].name,
                                   r["old"]["view"]): r for r in checks})
            for fut in concurrent.futures.as_completed(jobs):
                r = jobs[fut]
                try:
                    r["result"] = fut.result()
                except Exception as err:  # one bad object should not stop the rest
                    r["error"] = f"{type(err).__name__}: {err}"
                    r["notes"].append("failed: " + r["error"])
                print(f"  {r['name']}: " + ("done" if "error" not in r else r["error"]), file=sys.stderr)
                if args.verbose and isinstance(r.get("result"), dict):
                    v = r["result"]["view"]
                    print(f"    D={v['distance']:.3f} f={v['focal']:.4f} ncc={v['ncc']:.4f} edges={v['edges']:.2f}; "
                          "objective by D: " + " ".join(f"{d:g}:{c:.3f}" for d, c in v["curve"].items()),
                          file=sys.stderr)

        for r in rows:
            res = r.get("result")
            fresh = isinstance(res, dict)
            if not fresh and not (args.places and r["photo"] and r["old"]):
                continue
            old = r["old"] or {}
            rec = dict(old)
            if fresh:
                rec.update({"source": {"photo": r["photo"].name, "photo_sha256": r["hashes"]["photo_sha256"],
                                       "splat": r["splat"].name, "splat_sha256": r["hashes"]["splat_sha256"]},
                            "photo": res["photo"], "captured": res["captured"], "view": rounded(res["view"]),
                            "processed": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
                gps, same_photo = res["gps"], old.get("source", {}).get("photo_sha256") == \
                    r["hashes"]["photo_sha256"]
                if not res["has_up"]:
                    r["notes"].append("no tilt data, +z is up")
                if res["view"]["edge"]:
                    r["notes"].append("best distance at the edge of the sweep")
            else:
                gps, same_photo = read_photo_meta(r["photo"])["gps"], True
            if args.places or not (same_photo and old.get("place")):
                rec["place"] = None
                if gps is None:
                    r["notes"].append("no GPS")
                elif not args.no_geocode:
                    try:
                        rec["place"] = geocode(*gps)
                    except OSError as err:
                        r["notes"].append(f"place lookup failed ({err})")
            if rec.get("overrides") is None:
                rec.pop("overrides", None)
            order = ("source", "photo", "captured", "place", "view", "processed", "overrides")
            rec = {k: rec[k] for k in order if k in rec}
            (r["folder"] / RECORD).write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            r["old"] = rec
            r["state"] = "processed"
        for r in every:
            match = next((x for x in rows if x["name"] == r["name"]), None)
            if match is not None:
                r.update(match)
        n = write_manifest(args.root, every)
        print(f"wrote {MANIFEST} with {n} object(s)", file=sys.stderr)

    print(f"\n{'object':24} {'state':10} {'date':11} {'place':30} {'fit':>5}  notes")
    for r in rows:
        rec = r["old"] or {}
        ov = rec.get("overrides") or {}
        place = ov.get("place") or (rec.get("place") or {}).get("text", "")
        fit = fit_score(rec["view"]) if rec.get("view") else None
        notes = list(r["notes"])
        if fit is not None and fit < WEAK_FIT:
            notes.append("weak match: check fit-check.jpg")
        if ov.get("hidden"):
            notes.append("hidden")
        print(f"{r['name']:24} {r['state']:10} {(rec.get('captured') or {}).get('date', ''):11} "
              f"{place[:30]:30} {'' if fit is None else f'{fit:.2f}':>5}  {'; '.join(notes)}")


if __name__ == "__main__":
    main()
