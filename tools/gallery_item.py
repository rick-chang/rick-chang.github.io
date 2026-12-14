#!/usr/bin/env python3
r"""Prepare a photo and its single-image 3DGS reconstruction for gallery.html.

    pixi exec -s python=3.11 -s numpy -s pillow -s scipy -s py-opencv -- \
        python tools/gallery_item.py PHOTO.jpg SPLAT.spz --slug plate \
        [--title "..."] [--description "..."] [--location "..."] [--no-geocode]

Writes img/gallery/<slug>/{photo-1600.jpg, photo-800.jpg, <slug>.spz} and prints a
<figure> card to paste into gallery.html.  To check the fit, serve the site (for
example `python3 -m http.server`) and hover the card on gallery.html?align, which
holds a 50/50 crossfade of photo and splat: a good fit shows no ghosting.

The splat is expected in the reconstruction's camera frame: the input view looks
from the +x axis at the origin, with +z up and +y to the right.  What the script
recovers, so that js/gallery.js can start the 3D view exactly on top of the photo:

  view-distance  D, camera at (D, 0, 0)
  view-focal     f, focal length in photo heights
  view-center    (cx, cy), where the origin lands in the photo (0..1, y down)
  view-pivot     centre of the object, the point it turns around
  view-up        gravity "up" in splat coordinates, from the iPhone accelerometer
                 vector in Apple's MakerNote (defaults to +z without it)

D/f/cx/cy come from rendering the +x view of the splat (nearest splat per pixel)
and maximising masked normalised cross-correlation with the photo over a 2D
similarity and a sweep of D.
"""
import argparse
import datetime as dt
import gzip
import io
import json
import shutil
import struct
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageOps
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

WEB_SIZES = (1600, 800)  # long edge of the exported photos
FIT_H = 600              # photo height used for fitting
R = 400                  # canonical render size (pixels)
K = R / 2 / 1.1          # canonical pixels per unit at the origin's depth
SH_C0 = 0.28209479177387814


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
    return v / np.linalg.norm(v)


def read_photo_meta(path):
    im = Image.open(path)
    exif = im.getexif()
    sub = exif.get_ifd(ExifTags.IFD.Exif)
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    meta = {"orientation": exif.get(0x0112, 1), "lens": str(sub.get(0xA434, ""))}
    when = sub.get(0x9003) or exif.get(0x0132)
    if when:
        t = dt.datetime.strptime(str(when).strip("\0 "), "%Y:%m:%d %H:%M:%S")
        offset = str(sub.get(0x9011, "")).strip("\0 ")
        meta["datetime"] = t.isoformat() + (offset if len(offset) == 6 else "")
        meta["display_time"] = f"{t:%B} {t.day}, {t.year} · {t.hour % 12 or 12}:{t:%M} {'AM' if t.hour < 12 else 'PM'}"
    if 2 in gps and 4 in gps:
        def deg(v, ref):
            d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
            return -d if ref in ("S", "W") else d
        meta["lat"] = deg(gps[2], gps.get(1))
        meta["lon"] = deg(gps[4], gps.get(3))
    if "front" not in meta["lens"].lower():
        meta["up"] = world_up(apple_acceleration(sub), meta["orientation"])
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


def geocode(lat, lon):
    q = urllib.parse.urlencode(dict(format="jsonv2", lat=f"{lat:.6f}", lon=f"{lon:.6f}", zoom=14,
                                    addressdetails=1, **{"accept-language": "en"}))
    req = urllib.request.Request(f"https://nominatim.openstreetmap.org/reverse?{q}",
                                 headers={"User-Agent": "rick-chang.github.io gallery tool"})
    with urllib.request.urlopen(req, timeout=15) as r:
        a = json.load(r).get("address", {})
    place = a.get("city") or a.get("town") or a.get("village") or a.get("municipality") or a.get("county")
    region = a.get("state") if a.get("country_code") == "us" else a.get("country")
    return ", ".join(x for x in (place, region) if x)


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


def coarse_match(photo, tmpl, mask):
    """Global search of scale and position with masked template matching."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    t, m = tmpl[y0:y1, x0:x1], mask[y0:y1, x0:x1].astype(np.float32)
    best = (-2.0, None)
    for s in np.exp(np.linspace(np.log(0.25), np.log(3.5), 48)):
        tw, th = round(t.shape[1] * s), round(t.shape[0] * s)
        if min(tw, th) < 8 or tw >= photo.shape[1] or th >= photo.shape[0]:
            continue
        ts = cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        ms = (cv2.resize(m, (tw, th)) > 0.99).astype(np.float32)
        res = cv2.matchTemplate(photo, ts, cv2.TM_CCOEFF_NORMED, mask=np.repeat(ms[..., None], 3, 2))
        _, mx, _, loc = cv2.minMaxLoc(np.nan_to_num(res, nan=-2, posinf=-2, neginf=-2))
        if mx > best[0]:
            sx, sy = tw / t.shape[1], th / t.shape[0]
            best = (mx, ((sx + sy) / 2, loc[0] + (R / 2 - x0) * sx, loc[1] + (R / 2 - y0) * sy))
    return best[1]


def ncc(photo, tmpl, mask, s, px, py):
    ys, xs = np.nonzero(mask)
    X = px + s * (xs + 0.5 - R / 2) - 0.5
    Y = py + s * (ys + 0.5 - R / 2) - 0.5
    a = tmpl[ys, xs]
    b = np.stack([map_coordinates(photo[..., c], [Y, X], order=1, mode="nearest") for c in range(3)], -1)
    a, b = a - a.mean(0), b - b.mean(0)
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def refine(photo, tmpl, mask, init):
    s, px, py = init
    simplex = np.array([[s, px, py], [s * 1.01, px, py], [s, px + 1, py], [s, px, py + 1]])
    r = minimize(lambda p: -ncc(photo, tmpl, mask, *p), init, method="Nelder-Mead",
                 options=dict(xatol=1e-3, fatol=1e-7, initial_simplex=simplex))
    return -r.fun, tuple(r.x)


def fit_view(upright, pos, alpha, rgb):
    keep = alpha > 0.5
    pos, rgb = pos[keep], rgb[keep]
    small = lambda h: np.asarray(upright.resize((round(upright.width * h / upright.height), h),  # noqa: E731
                                                Image.LANCZOS)).astype(np.float32) / 255.0
    photo, coarse = small(FIT_H), small(FIT_H // 2)
    tmpl, mask = canonical_view(pos, rgb, 4.0)
    s, px, py = coarse_match(coarse, tmpl, mask)
    init = (s * 2, px * 2, py * 2)
    scores = {}
    for D in (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8.5, 10, 13, 16):
        tmpl, mask = canonical_view(pos, rgb, D)
        scores[D] = refine(photo, tmpl, mask, init)
        init = scores[D][1]
        print(f"  D={D:5.2f}  ncc={scores[D][0]:.4f}", file=sys.stderr)
    Ds = sorted(scores)
    i = max(range(len(Ds)), key=lambda k: scores[Ds[k]][0])
    best_D, (score, sol) = Ds[i], scores[Ds[i]]
    if 0 < i < len(Ds) - 1:  # parabola through the neighbours, in log D
        x = np.log(Ds[i - 1:i + 2])
        y = np.array([scores[d][0] for d in Ds[i - 1:i + 2]])
        a, b, _ = np.polyfit(x, y, 2)
        if a < 0:
            D = float(np.exp(np.clip(-b / (2 * a), x[0], x[2])))
            tmpl, mask = canonical_view(pos, rgb, D)
            sc, so = refine(photo, tmpl, mask, sol)
            if sc > score:
                best_D, score, sol = D, sc, so
    s, px, py = sol
    H, W = photo.shape[:2]
    return dict(distance=best_D, focal=s * K * best_D / H, center=(px / W, py / H), score=score)


def object_pivot(pos, alpha):
    p = pos[alpha > 0.5]
    return (np.percentile(p, 0.5, axis=0) + np.percentile(p, 99.5, axis=0)) / 2


# ----------------------------------------------------------------------------- main

def fmt(v, nd=4):
    return " ".join(f"{x:.{nd}f}".rstrip("0").rstrip(".") if abs(x) > 1e-9 else "0" for x in np.atleast_1d(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("splat")
    ap.add_argument("--slug", required=True, help="folder name under img/gallery/")
    ap.add_argument("--title", default="Untitled")
    ap.add_argument("--description", default="")
    ap.add_argument("--location", help="caption location (default: reverse-geocoded GPS)")
    ap.add_argument("--no-geocode", action="store_true", help="do not query OpenStreetMap Nominatim")
    ap.add_argument("--root", default=Path(__file__).resolve().parent.parent, type=Path,
                    help="website root (default: the repository containing this script)")
    args = ap.parse_args()

    out_dir = args.root / "img" / "gallery" / args.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    rel = f"img/gallery/{args.slug}"

    meta = read_photo_meta(args.photo)
    upright, written = export_photos(args.photo, out_dir, meta["icc"])
    splat_name = f"{args.slug}.spz"
    shutil.copyfile(args.splat, out_dir / splat_name)
    print(f"wrote {', '.join(str(p) for p, _ in written)}, {out_dir / splat_name}", file=sys.stderr)

    pos, alpha, rgb = read_spz(args.splat)
    print("fitting the +x view to the photo ...", file=sys.stderr)
    view = fit_view(upright, pos, alpha, rgb)
    print(f"  best D={view['distance']:.3f} f={view['focal']:.4f} center={fmt(view['center'])} "
          f"ncc={view['score']:.4f}", file=sys.stderr)
    if view["score"] < 0.6:
        print("  warning: weak match, check the alignment in the browser", file=sys.stderr)
    up = meta.get("up")
    if up is None:
        print("  no accelerometer data, using +z as up", file=sys.stderr)
        up = np.array([0.0, 0.0, 1.0])

    location = args.location
    if location is None and "lat" in meta and not args.no_geocode:
        try:
            location = geocode(meta["lat"], meta["lon"])
        except OSError as err:
            print(f"  reverse geocoding failed ({err}); pass --location", file=sys.stderr)
    location = location or "Location"

    (big, (w, h)), (small, _) = written
    ar = w / h
    time_html = (f'<time datetime="{meta["datetime"]}">{meta["display_time"]}</time>'
                 if "datetime" in meta else "")
    meta_html = "".join(x for x in (time_html, f"<span>{location}</span>") if x)
    print(f"""
<figure class="gallery-card" style="--ar: {ar:.4f}"
        data-splat="{rel}/{splat_name}"
        data-view-distance="{fmt(view['distance'], 3)}"
        data-view-focal="{fmt(view['focal'])}"
        data-view-center="{fmt(view['center'])}"
        data-view-pivot="{fmt(object_pivot(pos, alpha), 3)}"
        data-view-up="{fmt(up, 3)}"
        data-color-space="{meta['color_space']}">
    <div class="gallery-media">
        <img src="{rel}/{big.name}"
             srcset="{rel}/{small.name} {WEB_SIZES[1]}w, {rel}/{big.name} {WEB_SIZES[0]}w"
             sizes="(min-width: 768px) {round(ar * 540)}px, 100vw"
             width="{w}" height="{h}" alt="{args.title}" loading="lazy" decoding="async">
    </div>
    <figcaption class="gallery-caption">
        <h4>{args.title}</h4>
        <p class="gallery-meta">{meta_html}</p>
        <p class="gallery-description">{args.description}</p>
    </figcaption>
</figure>""")


if __name__ == "__main__":
    main()
