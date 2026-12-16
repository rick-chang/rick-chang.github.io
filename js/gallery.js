/*!
 * Gallery: photos that dissolve into their 3D Gaussian splat reconstructions.
 *
 * The wall of cards comes from the manifest named by .gallery-wall[data-manifest]
 * (written by tools/gallery_build.py): shuffled on every visit, packed into
 * columns by aspect ratio, and added a few at a time as the page scrolls.
 *
 * Every card pairs a photo with the splat reconstructed from it.  The splat is in
 * the reconstruction's camera frame: the input view looks from the +x axis at the
 * origin, +z up and +y right.  The card's data-view-* values give an off-axis
 * pinhole camera whose first frame lands on the photo, so the transition only has
 * to swap pixels: the surroundings fade to black and the object crossfades from
 * photo to splat.  After that the camera is the viewer's: drag to orbit (right- or
 * Shift-drag to pan), scroll or pinch to move closer, W A S D Q E to fly, the
 * arrows to orbit, R or a double-click to return to the photo's viewpoint.
 *
 * One WebGL renderer (three.js + Spark, https://sparkjs.dev) is shared by all
 * cards and moves into whichever card is being looked at.
 */

const MAX_DPR = 2;
const BLEED = 1;              // px the 3D canvas reaches past the photo on each side (gallery.css)
const BLEND_IN = 1.4;         // s, photo -> 3D
const BLEND_RUSH = 0.4;       // s, the same once the viewer starts steering
const BLEND_OUT = 0.9;        // s, 3D -> photo
const ENGAGE_IN = 0.35;       // s, hand the camera over to the viewer
const ENGAGE_OUT = 0.45;      // s, settle back onto the photo's viewpoint (longer from further away)
const RESET_TIME = 0.9;       // s, fly back to the photo's viewpoint (R, double-click)
const ORBIT_PER_HEIGHT = 3.2; // rad of orbit for a drag across the card's height
const TURN_RATE = 1.6;        // rad/s, arrow keys
const DOLLY_RATE = 0.9;       // share of the distance per second, W and S
const PAN_RATE = 0.6;         // card heights per second, A D Q E
const FAST = 3;               // Shift speeds the keys up
const WHEEL_ZOOM = 0.0015;    // per wheel pixel; trackpad pinches arrive as ctrl + wheel
const MAX_ELEVATION = rad(85);  // orbiting stops short of straight above or below
const EASE_INPUT = 0.06;      // s, pointer input easing
const TAP_SLOP = 8;           // px
const SWAY_YAW = rad(14);     // idle sway that hints at the depth, until the viewer steers
const SWAY_PERIOD = 7;        // s
const SWAY_DELAY = 1.5;       // s
const MAX_CACHED = window.matchMedia('(hover: none)').matches ? 2 : 3;  // reconstructions kept in memory
const BATCH = 9;              // cards added to the wall at a time
const AHEAD = 1200;           // px below the viewport at which the next cards are added
const COLUMN_MIN = 300;       // px, the narrowest column of the wall
// the photo's width on screen, for picking a file from srcset (see .gallery-wall in gallery.css)
const PHOTO_SIZES = '(min-width: 1004px) 420px, (min-width: 676px) 48vw, 100vw';

// Keys move the camera in its own frame (x right, y up, z back), as in Spark's FpsMovement.
const MOVE_KEYS = {
    KeyW: [0, 0, -1], KeyS: [0, 0, 1], KeyA: [-1, 0, 0], KeyD: [1, 0, 0], KeyQ: [0, -1, 0], KeyE: [0, 1, 0],
};
// Arrows orbit the camera, as [yaw, pitch] for orbit().
const TURN_KEYS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

// Linear-light conversions between the splat's colour encoding and the canvas.
const P3_TO_SRGB = [1.2249401, -0.2249404, 0, -0.0420569, 1.0420571, 0, -0.0196376, -0.0786361, 1.0982735];
const SRGB_TO_P3 = [0.8224621, 0.177538, 0, 0.0331941, 0.9668058, 0, 0.0170827, 0.0723974, 0.9105199];

const VERTEX_SHADER = `
in vec3 position;
out vec2 vUv;
void main() {
    vUv = position.xy * 0.5 + 0.5;
    gl_Position = vec4(position.xy, 0.0, 1.0);
}`;

// Composited over the <img> by the browser (premultiplied alpha), so the photo
// itself never has to be drawn here: result = C + (1 - A) * photo.
const FRAGMENT_SHADER = `
precision highp float;
uniform sampler2D uSplat;  // splats, premultiplied, transparent background
uniform float uBlend;      // object: photo -> splat
uniform float uDim;        // surroundings: photo -> black
uniform vec2 uCenter;      // object centre (uv)
uniform vec2 uAspect;
uniform float uRadius;
uniform bool uConvert;
uniform mat3 uGamut;
in vec2 vUv;
out vec4 outColor;

vec3 decode(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
}
vec3 encode(vec3 c) {
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}

void main() {
    vec4 s = texture(uSplat, vUv);
    float a = clamp(s.a, 0.0, 1.0);
    vec3 rgb = a > 0.0 ? clamp(s.rgb / a, 0.0, 1.0) : vec3(0.0);
    if (uConvert) {
        rgb = encode(clamp(uGamut * decode(rgb), 0.0, 1.0));
    }
    // the darkness closes in from the edges toward the object
    float r = clamp(length((vUv - uCenter) * uAspect) / uRadius, 0.0, 1.0);
    float dim = smoothstep(0.0, 1.0, uDim * 1.6 - (1.0 - r) * 0.6);
    float keep = (1.0 - uBlend) * (1.0 - dim * (1.0 - a));
    outColor = vec4(uBlend * a * rgb, 1.0 - keep);
}`;

const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const canHover = window.matchMedia('(hover: hover)').matches;
// gallery.html?align holds a 50/50 crossfade on black: a misfit view shows up as ghosting.
const ALIGN_CHECK = new URLSearchParams(window.location.search).has('align');
const MAX_BLEND = ALIGN_CHECK ? 0.675 : 1;

const has3D = 'WebGL2RenderingContext' in window;
if (!has3D) document.documentElement.classList.add('gallery-no-3d');
const states = [];            // the interactive cards, as they are added to the wall
const byMedia = new Map();
const cache = [];             // cards holding a loaded splat, most recently used last
const held = new Set();       // movement keys held down
let fastKeys = false;         // Shift
let libs = null;
let enginePromise = null;
let engine = null;
let live = null;              // the card the renderer currently draws into
let raf = 0;
let lastTime = 0;

function rad(deg) {
    return deg * Math.PI / 180;
}

function clamp(x, lo, hi) {
    return Math.min(hi, Math.max(lo, x));
}

function smooth(x) {
    x = clamp(x, 0, 1);
    return x * x * (3 - 2 * x);
}

function numbers(text, count, fallback) {
    const v = String(text || '').trim().split(/[\s,]+/).map(Number);
    return v.length === count && v.every(Number.isFinite) ? v : fallback;
}

function normalize(v) {
    const n = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / n, v[1] / n, v[2] / n];
}

function readView(card) {
    const d = card.dataset;
    return {
        splat: d.splat,
        distance: Number(d.viewDistance) || 3,
        focal: Number(d.viewFocal) || 1.5,
        center: numbers(d.viewCenter, 2, [0.5, 0.5]),
        pivot: numbers(d.viewPivot, 3, [0, 0, 0]),
        up: normalize(numbers(d.viewUp, 3, [0, 0, 1])),
        colorSpace: d.colorSpace === 'srgb' ? 'srgb' : 'display-p3',
    };
}

function setupCard(card) {
    const media = card.querySelector('.gallery-media');
    const img = media.querySelector('img');
    const badge = document.createElement('span');
    badge.className = 'gallery-badge';
    badge.textContent = '3D';
    badge.setAttribute('aria-hidden', 'true');
    const help = document.createElement('span');
    help.className = 'gallery-help';
    help.setAttribute('aria-hidden', 'true');
    const helpText = document.createElement('span');
    helpText.textContent = canHover ? 'Drag to rotate \u00b7 W A S D Q E to move' : 'Drag to rotate \u00b7 Pinch to zoom';
    help.appendChild(helpText);
    const progress = document.createElement('span');
    progress.className = 'gallery-progress';
    const bar = document.createElement('span');
    progress.appendChild(bar);
    media.append(badge, help, progress);
    if (img) img.draggable = false;
    media.tabIndex = 0;
    media.setAttribute('role', 'button');
    media.setAttribute('aria-pressed', 'false');
    const place = card.dataset.place;
    media.setAttribute('aria-label', 'Show ' + (place ? 'the photo from ' + place : 'this photo') + ' in 3D');

    const state = {
        card, media, badge, bar,
        view: readView(card),
        mesh: null, loading: null, failed: false,
        active: false, via: null,           // 'mouse' | 'touch' | 'keyboard'
        ready: false, threeD: false, covered: false, wasMoving: false, redraw: false,
        blend: 0, engage: 0, settle: ENGAGE_OUT,
        home: null, pose: null,             // the photo's camera and the viewer's, see homePose()
        pending: { yaw: 0, pitch: 0, panX: 0, panY: 0, zoom: 0 },  // eased pointer input; zoom is a log factor
        reset: null,
        interacted: false, engaged: false, idle: 0,
        pointers: new Map(), press: null, pinch: null, dragMode: 'orbit', gestureScale: 1,
        swayAmp: 0, swayPhase: 0, swayDue: false,
    };

    media.addEventListener('pointerenter', (e) => {
        if (e.pointerType === 'mouse') activate(state, 'mouse');
    });
    media.addEventListener('pointerleave', (e) => {
        if (e.pointerType === 'mouse' && !state.pointers.size) deactivate(state);
    });
    media.addEventListener('pointerdown', (e) => onPointerDown(state, e));
    media.addEventListener('pointermove', (e) => onPointerMove(state, e));
    media.addEventListener('pointerup', (e) => onPointerUp(state, e));
    media.addEventListener('pointercancel', (e) => {
        state.pointers.delete(e.pointerId);
        state.pinch = null;
        if (!state.pointers.size) {
            state.press = null;
            endDrag(state);
        }
    });
    media.addEventListener('wheel', (e) => onWheel(state, e), { passive: false });
    // Safari reports a trackpad pinch as gesture events rather than ctrl + wheel
    media.addEventListener('gesturestart', (e) => onGesture(state, e));
    media.addEventListener('gesturechange', (e) => onGesture(state, e));
    media.addEventListener('dblclick', () => {
        if (state.via === 'mouse') resetView(state);
    });
    media.addEventListener('contextmenu', (e) => {
        if (state.threeD) e.preventDefault();  // right-drag pans
    });
    media.addEventListener('keydown', (e) => onKey(state, e));
    media.addEventListener('blur', () => {
        if (state.via === 'keyboard') deactivate(state);
    });
    return state;
}

/* ------------------------------------------------------------------ input */

// Whether the camera is the viewer's to move.
function steerable(state) {
    return state.active && live === state && state.ready && !!state.pose;
}

function onPointerDown(state, e) {
    if (e.pointerType === 'mouse' && e.button > 2) return;
    state.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (state.pointers.size === 1) {
        state.press = { id: e.pointerId, x: e.clientX, y: e.clientY, t: performance.now(), moved: false };
    } else if (state.press) {
        state.press.moved = true;  // a second finger: pinching, not tapping
    }
    state.dragMode = e.pointerType === 'mouse' && (e.button !== 0 || e.shiftKey) ? 'pan' : 'orbit';
    if (e.pointerType === 'mouse') {
        // the release comes back here even outside the card (touches are captured anyway)
        state.media.setPointerCapture(e.pointerId);
        e.preventDefault();
    }
    if (steerable(state)) state.card.classList.add('is-dragging');
}

function onPointerMove(state, e) {
    const p = state.pointers.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p.x;
    const dy = e.clientY - p.y;
    p.x = e.clientX;
    p.y = e.clientY;
    const press = state.press;
    if (press && !press.moved && Math.hypot(e.clientX - press.x, e.clientY - press.y) > TAP_SLOP) press.moved = true;
    if (!steerable(state)) return;
    // a touch that has not travelled may still be a tap
    if (e.pointerType !== 'mouse' && press && !press.moved && state.pointers.size < 2) return;
    const h = state.media.clientHeight || 1;
    if (state.pointers.size >= 2) {
        pinch(state, h);
    } else if (state.dragMode === 'pan') {
        panPixels(state, dx, dy, h);
    } else {
        // the object follows the drag: the camera goes the other way
        state.pending.yaw -= dx / h * ORBIT_PER_HEIGHT;
        state.pending.pitch -= dy / h * ORBIT_PER_HEIGHT;
    }
    interact(state);
    requestFrame();
}

function onPointerUp(state, e) {
    state.pointers.delete(e.pointerId);
    state.pinch = null;
    if (state.pointers.size) return;
    const press = state.press;
    state.press = null;
    endDrag(state);
    const tap = press && press.id === e.pointerId && !press.moved && performance.now() - press.t < 500;
    if (tap && e.pointerType !== 'mouse') {
        if (state.active) deactivate(state);
        else activate(state, 'touch');
    }
}

function endDrag(state) {
    state.card.classList.remove('is-dragging');
}

// Two fingers: their spread moves the camera closer, their midpoint pans.
function pinch(state, h) {
    const [a, b] = state.pointers.values();
    const now = { dist: Math.hypot(a.x - b.x, a.y - b.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    const before = state.pinch;
    state.pinch = now;
    if (!before || now.dist < 1) return;
    state.pending.zoom += Math.log(before.dist / now.dist);
    panPixels(state, now.x - before.x, now.y - before.y, h);
}

function panPixels(state, dx, dy, h) {
    // world units per pixel at the depth of the orbit centre
    const k = state.pose.o.z / (state.view.focal * h);
    state.pending.panX -= dx * k;
    state.pending.panY += dy * k;
}

function onWheel(state, e) {
    // until the viewer has started steering, the wheel scrolls the page
    if (!steerable(state) || !(state.engaged || e.ctrlKey)) return;
    e.preventDefault();
    const px = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
    state.pending.zoom += px * WHEEL_ZOOM * (e.ctrlKey ? 8 : 1);
    interact(state);
    requestFrame();
}

function onGesture(state, e) {
    if (!steerable(state)) return;
    e.preventDefault();  // instead of zooming the page
    // on a touch screen the same pinch also arrives as pointers, handled by pinch()
    if (state.pointers.size || !(e.scale > 0)) return;
    if (e.type === 'gesturestart') {
        state.gestureScale = e.scale;
        return;
    }
    state.pending.zoom += Math.log(state.gestureScale / e.scale);
    state.gestureScale = e.scale;
    interact(state);
    requestFrame();
}

function onKey(state, e) {
    if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        if (state.active) deactivate(state);
        else activate(state, 'keyboard');
    }
}

document.addEventListener('keydown', (e) => {
    const state = states.find((s) => s.active);
    if (!state || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target instanceof Element && e.target.closest('input, textarea, select, [contenteditable]')) return;
    fastKeys = e.shiftKey;
    // like the wheel, the arrows scroll the page until the viewer has started steering
    const turn = e.code in TURN_KEYS && (state.engaged || state.via === 'keyboard');
    if (e.code in MOVE_KEYS || turn) {
        e.preventDefault();
        if (!held.has(e.code)) {
            held.add(e.code);
            interact(state);
        }
        requestFrame();
    } else if (e.code === 'KeyR') {
        e.preventDefault();
        resetView(state);
    } else if (e.key === 'Escape') {
        deactivate(state);
    }
});
document.addEventListener('keyup', (e) => {
    held.delete(e.code);
    fastKeys = e.shiftKey;
});
window.addEventListener('blur', () => held.clear());

// A tap elsewhere, or scrolling the card away, puts a tapped card back.
document.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse') return;
    for (const s of states) {
        if (s.active && s.via === 'touch' && !s.media.contains(e.target)) deactivate(s);
    }
}, { passive: true });

const visibility = 'IntersectionObserver' in window && new IntersectionObserver((entries) => {
    for (const entry of entries) {
        const s = byMedia.get(entry.target);
        if (s && s.active && s.via !== 'mouse' && entry.intersectionRatio < 0.2) deactivate(s);
    }
}, { threshold: [0, 0.2] });

// The viewer has taken over: stop the idle sway where it is and hide the hint.
function interact(state) {
    if (state.swayAmp > 0 && state.pose && live === state) {
        state.pose.q.premultiply(engine.tmp.qa.setFromAxisAngle(engine.up, swayAngle(state)));
    }
    state.swayAmp = 0;
    state.interacted = true;
    state.engaged = true;
    state.reset = null;
    state.card.classList.add('has-moved');
}

function resetView(state) {
    if (!steerable(state)) return;
    state.reset = { from: copyPose(newPose(), state.pose), t: 0 };
    clearPending(state);
    requestFrame();
}

function clearPending(state) {
    const p = state.pending;
    p.yaw = p.pitch = p.panX = p.panY = p.zoom = 0;
}

/* ------------------------------------------------------------------ state */

function activate(state, via) {
    if (state.failed) return;
    for (const other of states) {
        if (other !== state && other.active) deactivate(other);
    }
    state.active = true;
    state.via = via;
    state.idle = 0;
    state.card.classList.add('is-active');
    state.media.setAttribute('aria-pressed', 'true');
    getEngine()
        .then(() => loadSplat(state))
        .then(() => {
            if (state.active) goLive(state);
        })
        .catch(() => {});
}

function deactivate(state) {
    if (!state.active) return;
    state.active = false;
    state.via = null;
    state.press = null;
    state.pinch = null;
    state.pointers.clear();
    held.clear();
    endDrag(state);
    state.settle = settleTime(state);
    state.card.classList.remove('is-active');
    state.media.setAttribute('aria-pressed', 'false');
    requestFrame();
}

// Back on the photo: forget where the viewer took the camera.
function rest(state) {
    if (state.pose) copyPose(state.pose, state.home);
    clearPending(state);
    state.reset = null;
    state.interacted = false;
    state.engaged = false;
    state.idle = 0;
    state.swayAmp = 0;
    state.card.classList.remove('has-moved');
}

function setThreeD(state, on) {
    if (state.threeD === on) return;
    state.threeD = on;
    state.card.classList.toggle('is-3d', on);
    if (engine && live === state) engine.canvas.style.visibility = on ? 'visible' : 'hidden';
}

// While the 3D view is opaque, hide the photo under it: where a card's edge falls between
// device pixels, the browser blends both edges into those pixels, and a bright photo showed
// through as a thin light line around the black view.
function setCovered(state, on) {
    if (state.covered === on) return;
    state.covered = on;
    state.card.classList.toggle('is-covered', on);
}

/* ------------------------------------------------------------------ camera */

// A camera pose relative to an orbit centre c: orientation q, and the camera's
// offset from c in its own frame, o (o.z is the depth of c in front of it).
// Orbiting turns q about c and leaves o alone, so the centre stays put on screen;
// blending two poses swings the camera around c rather than through it.
function newPose() {
    const { THREE } = engine;
    return { c: new THREE.Vector3(), q: new THREE.Quaternion(), o: new THREE.Vector3() };
}

function copyPose(dst, src) {
    dst.c.copy(src.c);
    dst.q.copy(src.q);
    dst.o.copy(src.o);
    return dst;
}

function mixPose(dst, a, b, t) {
    dst.c.lerpVectors(a.c, b.c, t);
    dst.q.slerpQuaternions(a.q, b.q, t);
    dst.o.lerpVectors(a.o, b.o, t);
    return dst;
}

// The photo's camera: at (D, 0, 0) looking at the origin, +z up; it orbits the
// object's centre.
function homePose(view) {
    const { THREE } = engine;
    const eye = new THREE.Vector3(view.distance, 0, 0);
    const pose = newPose();
    pose.q.setFromRotationMatrix(new THREE.Matrix4().lookAt(eye, new THREE.Vector3(), new THREE.Vector3(0, 0, 1)));
    pose.c.fromArray(view.pivot);
    pose.o.copy(eye).sub(pose.c).applyQuaternion(pose.q.clone().invert());
    return pose;
}

// Turn the camera about the orbit centre: yaw about the vertical, pitch about the
// camera's horizontal axis, short of looking straight down or up.
function orbit(state, yaw, pitch) {
    const { qa, v, w } = engine.tmp;
    const { q, o } = state.pose;
    const up = engine.up;
    if (yaw) q.premultiply(qa.setFromAxisAngle(up, yaw));
    if (pitch) {
        const before = elevation(v.copy(o).applyQuaternion(q), up);
        qa.setFromAxisAngle(w.set(1, 0, 0).applyQuaternion(q), pitch).multiply(q);
        const after = elevation(v.copy(o).applyQuaternion(qa), up);
        if (Math.abs(after) <= MAX_ELEVATION || Math.abs(after) < Math.abs(before)) q.copy(qa);
    }
}

function elevation(v, up) {
    return Math.asin(clamp(v.dot(up) / (v.length() || 1), -1, 1));
}

// Move along the view axis; going past the orbit centre carries it along.
function dolly(state, forward) {
    const { c, q, o } = state.pose;
    const near = 0.05 * state.home.o.z;
    let z = o.z - forward;
    if (z < near) {
        c.add(engine.tmp.v.set(0, 0, z - near).applyQuaternion(q));
        z = near;
    }
    o.z = Math.min(4 * state.home.o.z, z);
    keepNear(state);
}

// Scale the distance to the orbit centre (wheel, pinch); this one stops at it.
function zoom(state, factor) {
    const o = state.pose.o;
    o.z = clamp(o.z * factor, 0.05 * state.home.o.z, 4 * state.home.o.z);
}

function pan(state, dx, dy) {
    state.pose.c.add(engine.tmp.v.set(dx, dy, 0).applyQuaternion(state.pose.q));
    keepNear(state);
}

// Keep the orbit centre within reach of the object, so that it cannot be lost.
function keepNear(state) {
    const { c } = state.pose;
    const home = state.home.c;
    const max = 2 * state.home.o.length();
    const d = c.distanceTo(home);
    if (d > max) c.sub(home).multiplyScalar(max / d).add(home);
}

function settleTime(state) {
    if (!state.pose) return ENGAGE_OUT;
    const { pose, home } = state;
    const turn = pose.q.angleTo(home.q) / Math.PI;
    const shift = Math.min(1, pose.c.distanceTo(home.c) / home.o.length());
    const depth = Math.min(1, Math.abs(Math.log(pose.o.z / home.o.z)) / 2);
    return ENGAGE_OUT * (1 + 1.5 * turn + shift + depth);
}

function swayAngle(state) {
    return state.swayAmp * SWAY_YAW * Math.sin(2 * Math.PI * state.swayPhase);
}

// Apply the viewer's input to the camera; true while it is still moving.
function steer(state, dt) {
    if (!steerable(state)) return false;
    if (state.reset) {
        const r = state.reset;
        r.t = Math.min(1, r.t + dt / RESET_TIME);
        mixPose(state.pose, r.from, state.home, smooth(r.t));
        if (r.t >= 1) state.reset = null;
        return true;
    }
    let moving = false;
    // pointer input, eased
    const p = state.pending;
    const a = 1 - Math.exp(-dt / EASE_INPUT);
    if (Math.abs(p.yaw) + Math.abs(p.pitch) > 1e-5) {
        orbit(state, p.yaw * a, p.pitch * a);
        p.yaw *= 1 - a;
        p.pitch *= 1 - a;
        moving = true;
    } else {
        p.yaw = p.pitch = 0;
    }
    if (Math.abs(p.panX) + Math.abs(p.panY) > 1e-6 * state.home.o.z) {
        pan(state, p.panX * a, p.panY * a);
        p.panX *= 1 - a;
        p.panY *= 1 - a;
        moving = true;
    } else {
        p.panX = p.panY = 0;
    }
    if (Math.abs(p.zoom) > 1e-5) {
        zoom(state, Math.exp(p.zoom * a));
        p.zoom *= 1 - a;
        moving = true;
    } else {
        p.zoom = 0;
    }
    // keys, at a steady speed
    if (held.size) {
        let mx = 0, my = 0, mz = 0, ty = 0, tp = 0;
        for (const code of held) {
            const m = MOVE_KEYS[code];
            const t = TURN_KEYS[code];
            if (m) {
                mx += m[0];
                my += m[1];
                mz += m[2];
            }
            if (t) {
                ty += t[0];
                tp += t[1];
            }
        }
        const speed = (fastKeys ? FAST : 1) * dt;
        // at least a third of the photo's distance, so that keys still get somewhere up close
        const reach = Math.max(state.pose.o.z, 0.3 * state.home.o.z);
        if (mz) dolly(state, -mz * DOLLY_RATE * reach * speed);
        if (mx || my) {
            const k = PAN_RATE * reach / state.view.focal * speed;
            pan(state, mx * k, my * k);
        }
        if (ty || tp) orbit(state, ty * TURN_RATE * speed, tp * TURN_RATE * speed);
        moving = true;
    }
    return moving;
}

/* ------------------------------------------------------------------ engine */

function loadLibs() {
    if (!libs) libs = Promise.all([import('three'), import('@sparkjsdev/spark')]);
    return libs;
}

function getEngine() {
    if (!enginePromise) {
        enginePromise = loadLibs().then(([THREE, SPARK]) => {
            engine = createEngine(THREE, SPARK);
            return engine;
        });
        enginePromise.catch((err) => {
            console.warn('[gallery] 3D view unavailable:', err);
            document.documentElement.classList.add('gallery-no-3d');
            for (const s of states) {
                s.failed = true;
                s.active = false;
                s.card.classList.remove('is-active', 'is-loading');
                s.card.classList.add('no-3d');
                s.media.setAttribute('aria-pressed', 'false');
                s.media.setAttribute('aria-disabled', 'true');
            }
        });
    }
    return enginePromise;
}

function createEngine(THREE, SPARK) {
    const canvas = document.createElement('canvas');
    canvas.className = 'gallery-canvas';
    canvas.setAttribute('aria-hidden', 'true');
    canvas.style.visibility = 'hidden';
    const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, premultipliedAlpha: true, antialias: false });
    renderer.setPixelRatio(1);
    renderer.autoClear = false;

    // Splat colours carry the photo's encoding (usually Display P3 on iPhone), so
    // tag the canvas the same way and the browser manages both identically.
    const gl = renderer.getContext();
    let canvasSpace = 'srgb';
    try {
        if ('drawingBufferColorSpace' in gl) {
            gl.drawingBufferColorSpace = 'display-p3';
            if (gl.drawingBufferColorSpace === 'display-p3') canvasSpace = 'display-p3';
        }
    } catch (err) {
        canvasSpace = 'srgb';
    }

    const spark = new SPARK.SparkRenderer({ renderer, onDirty: requestFrame });
    // Spark linearises colours when drawing into a render target; keep them as
    // encoded so the composite reproduces the photo's pixels.
    const sparkBeforeRender = spark.onBeforeRender;
    spark.onBeforeRender = function (...args) {
        sparkBeforeRender.apply(this, args);
        this.uniforms.encodeLinear.value = false;
    };
    const scene = new THREE.Scene();
    scene.add(spark);
    const stage = new THREE.Group();  // holds the live card's splat
    scene.add(stage);
    const camera = new THREE.PerspectiveCamera();
    camera.near = 0.01;
    camera.far = 100;

    const target = new THREE.WebGLRenderTarget(1, 1, {
        depthBuffer: false,
        generateMipmaps: false,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
    });
    const uniforms = {
        uSplat: { value: target.texture },
        uBlend: { value: 0 },
        uDim: { value: 0 },
        uCenter: { value: new THREE.Vector2(0.5, 0.5) },
        uAspect: { value: new THREE.Vector2(1, 1) },
        uRadius: { value: 1 },
        uConvert: { value: false },
        uGamut: { value: new THREE.Matrix3() },
    };
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    const quad = new THREE.Mesh(geometry, new THREE.RawShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: VERTEX_SHADER,
        fragmentShader: FRAGMENT_SHADER,
        uniforms,
        blending: THREE.NoBlending,
        depthTest: false,
        depthWrite: false,
    }));
    quad.frustumCulled = false;
    const overlay = new THREE.Scene();
    overlay.add(quad);

    const resizer = new ResizeObserver(() => {
        if (live) {
            fitCanvas(live);
            requestFrame();
        }
    });

    return {
        THREE, SPARK, renderer, canvas, canvasSpace, spark, scene, stage, camera, target, uniforms,
        overlay, overlayCamera: new THREE.Camera(), resizer,
        up: new THREE.Vector3(0, 0, 1),  // the live card's vertical, in splat coordinates
        photo: new THREE.Vector2(1, 1),  // the live card's photo, in CSS px
        tmp: {
            pose: { c: new THREE.Vector3(), q: new THREE.Quaternion(), o: new THREE.Vector3() },
            qa: new THREE.Quaternion(), v: new THREE.Vector3(), w: new THREE.Vector3(),
        },
    };
}

function loadSplat(state) {
    if (state.mesh) return Promise.resolve(state.mesh);
    if (!state.loading) {
        state.card.classList.add('is-loading');
        state.bar.style.width = '0';
        const mesh = new engine.SPARK.SplatMesh({
            url: state.view.splat,
            onProgress: (e) => {
                if (e.lengthComputable && e.total) state.bar.style.width = (100 * e.loaded / e.total).toFixed(1) + '%';
            },
        });
        state.loading = mesh.initialized.then(() => {
            state.mesh = mesh;
            state.card.classList.remove('is-loading');
            remember(state);
            return mesh;
        }, (err) => {
            console.warn('[gallery] could not load ' + state.view.splat, err);
            state.failed = true;
            state.loading = null;
            state.active = false;
            state.card.classList.remove('is-loading', 'is-active');
            state.card.classList.add('no-3d');
            state.media.setAttribute('aria-pressed', 'false');
            state.media.setAttribute('aria-disabled', 'true');
            throw err;
        });
    }
    return state.loading;
}

function remember(state) {
    const i = cache.indexOf(state);
    if (i >= 0) cache.splice(i, 1);
    cache.push(state);
    while (cache.length > MAX_CACHED) {
        const old = cache.find((s) => s !== live && !s.active);
        if (!old) break;
        cache.splice(cache.indexOf(old), 1);
        old.mesh.dispose();
        old.mesh = null;
        old.loading = null;
    }
}

// Move the renderer into this card.
function goLive(state) {
    if (live === state) {
        requestFrame();
        return;
    }
    if (live) retire(live);
    live = state;
    remember(state);

    const { view, mesh } = state;
    if (!state.home) {
        state.home = homePose(view);
        state.pose = copyPose(newPose(), state.home);
    }
    engine.stage.clear();
    engine.stage.add(mesh);
    engine.up.fromArray(view.up);

    const convert = view.colorSpace !== engine.canvasSpace;
    engine.uniforms.uConvert.value = convert;
    if (convert) engine.uniforms.uGamut.value.set(...(view.colorSpace === 'display-p3' ? P3_TO_SRGB : SRGB_TO_P3));

    state.media.insertBefore(engine.canvas, state.badge);
    engine.canvas.style.visibility = 'hidden';
    engine.resizer.disconnect();
    engine.resizer.observe(state.media);
    fitCanvas(state);
    state.ready = false;
    render(state);  // hands the new splats to Spark, which sorts them in the background
    requestFrame();
}

// Hand the renderer over: freeze this card's last frame and fade it out.
function retire(state) {
    if (state.blend > 0 && state.ready) {
        render(state);
        const snap = document.createElement('canvas');
        snap.className = 'gallery-snapshot';
        snap.width = engine.canvas.width;
        snap.height = engine.canvas.height;
        const ctx = snap.getContext('2d', { colorSpace: engine.canvasSpace }) || snap.getContext('2d');
        ctx.drawImage(engine.canvas, 0, 0);
        state.media.insertBefore(snap, state.badge);
        snap.getBoundingClientRect();
        snap.style.opacity = '0';
        const remove = () => snap.remove();
        snap.addEventListener('transitionend', remove, { once: true });
        setTimeout(remove, 1200);
    }
    state.blend = 0;
    state.engage = 0;
    state.ready = false;
    rest(state);
    setCovered(state, false);  // the photo shows again under the fading snapshot
    setThreeD(state, false);
}

function fitCanvas(state) {
    const r = state.media.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    // the canvas reaches BLEED px past the photo on every side (see .gallery-media canvas)
    const cw = r.width + 2 * BLEED;
    const ch = r.height + 2 * BLEED;
    const w = Math.max(2, Math.round(cw * dpr));
    const h = Math.max(2, Math.round(ch * dpr));
    if (engine.canvas.width !== w || engine.canvas.height !== h) {
        engine.renderer.setSize(w, h, false);
        engine.target.setSize(w, h);
        state.redraw = true;
    }
    engine.photo.set(Math.max(1, r.width), Math.max(1, r.height));
    // the object's centre in canvas uv (y up), and its distance to the farthest corner
    const [cx, cy] = state.view.center;
    const u0 = (BLEED + cx * r.width) / cw;
    const v0 = 1 - (BLEED + cy * r.height) / ch;
    const a = cw / ch;
    const u = engine.uniforms;
    u.uCenter.value.set(u0, v0);
    u.uAspect.value.set(a, 1);
    u.uRadius.value = Math.max(
        Math.hypot(u0 * a, v0), Math.hypot((1 - u0) * a, v0),
        Math.hypot(u0 * a, 1 - v0), Math.hypot((1 - u0) * a, 1 - v0));
}

// Spark sorts in the background and keeps showing the previous splats until it is
// done; wait until the buffer it draws and the one it works on hold only ours, so
// the previous card's object never shows up in this one.
function splatsShown(mesh) {
    const { display, current } = engine.spark;
    const only = (acc) => !!acc && acc.mapping.length > 0 && acc.mapping.every((m) => m.node === mesh);
    return only(display) && only(current);
}

/* ------------------------------------------------------------------ frame loop */

function requestFrame() {
    if (!raf) raf = requestAnimationFrame(frame);
}

function frame(now) {
    raf = 0;
    const state = live;
    if (!state || !engine) {
        lastTime = 0;
        return;
    }
    if (!state.ready) {
        state.ready = splatsShown(state.mesh);
        if (!state.ready) {
            // Nothing to show yet: render only when Spark has made progress (it calls
            // onDirty), which lets it continue, rather than redrawing every frame.
            if (engine.spark.dirty) render(state);
            lastTime = 0;
            return;
        }
    }
    // capped, so that a hitch (say, a splat upload) does not skip the transition
    const dt = lastTime ? Math.min(0.1, (now - lastTime) / 1000) : 1 / 60;
    lastTime = now;
    const moving = step(state, dt);
    // Spark marks itself dirty when a new sort lands; otherwise a settled view needs no redraw
    if (moving || state.wasMoving || state.redraw || engine.spark.dirty) {
        render(state);
        state.redraw = false;
    }
    state.wasMoving = moving;
    if (moving || state.swayDue) requestFrame();
    else lastTime = 0;
}

// Advance the transition, the viewer's camera and the idle sway of a ready card;
// true while anything is still changing.
function step(state, dt) {
    const blendTarget = state.active ? MAX_BLEND : 0;
    if (state.active) {
        state.blend = Math.min(MAX_BLEND, state.blend + dt / (state.interacted ? BLEND_RUSH : BLEND_IN));
        if (state.blend >= 1) state.engage = Math.min(1, state.engage + dt / ENGAGE_IN);
    } else {
        state.engage = Math.max(0, state.engage - dt / state.settle);
        if (state.engage < 0.3) state.blend = Math.max(0, state.blend - dt / BLEND_OUT);
        if (state.blend === 0) rest(state);
    }
    setThreeD(state, state.blend > 0);
    setCovered(state, state.active && state.blend >= 1);

    const steering = steer(state, dt);

    // until the viewer steers, a gentle sway shows that the photo has depth
    const idle = state.active && state.engage >= 1 && !state.interacted && !reducedMotion;
    if (idle) state.idle += dt;
    const sway = idle && state.idle > SWAY_DELAY;
    if (sway && state.swayAmp === 0) state.swayPhase = 0;  // start from rest
    state.swayAmp = sway ? Math.min(1, state.swayAmp + dt / 2.5) : Math.max(0, state.swayAmp - dt / 0.4);
    state.swayPhase = (state.swayPhase + dt / SWAY_PERIOD) % 1;
    state.swayDue = idle && !sway;  // the delay ticks by without redrawing

    const engageTarget = state.active && state.blend >= 1 ? 1 : 0;
    return steering || state.blend !== blendTarget || state.engage !== engageTarget || state.swayAmp > 0;
}

function render(state) {
    const { renderer, camera, target, uniforms, tmp } = engine;
    const view = state.view;

    // the photo's camera, handed over to the viewer's as the transition completes
    const pose = mixPose(tmp.pose, state.home, state.pose, smooth(state.engage));
    const sway = swayAngle(state);
    if (sway) pose.q.premultiply(tmp.qa.setFromAxisAngle(engine.up, sway));
    camera.quaternion.copy(pose.q);
    camera.position.copy(pose.o).applyQuaternion(pose.q).add(pose.c);
    camera.updateMatrixWorld();

    // the photo's intrinsics, off-axis so that the origin lands at view.center; the frustum
    // reaches BLEED px further on each side, as the canvas does past the photo
    const [cx, cy] = view.center;
    const n = camera.near;
    const { x: W, y: H } = engine.photo;
    const k = n / (view.focal * H);
    camera.projectionMatrix.makePerspective(
        -k * (cx * W + BLEED), k * ((1 - cx) * W + BLEED),
        k * (cy * H + BLEED), -k * ((1 - cy) * H + BLEED), n, camera.far);
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();

    renderer.setRenderTarget(target);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, false, false);
    renderer.render(engine.scene, camera);

    const b = state.blend;
    uniforms.uDim.value = smooth(b / 0.7);
    uniforms.uBlend.value = smooth((b - 0.35) / 0.65);
    renderer.setRenderTarget(null);
    renderer.render(engine.overlay, engine.overlayCamera);
}

// Fetch the libraries once the page has settled, so the first hover is quick.
function warmSoon() {
    const warm = () => loadLibs().catch(() => {});
    const idle = () => {
        if ('requestIdleCallback' in window) window.requestIdleCallback(warm, { timeout: 3000 });
        else setTimeout(warm, 1500);
    };
    if (document.readyState === 'complete') idle();
    else window.addEventListener('load', idle, { once: true });
}

/* ------------------------------------------------------------------ wall */

const wall = document.querySelector('.gallery-wall[data-manifest]');
const shown = [];             // cards on the wall, in the order they were drawn
let pending = [];             // manifest items not on the wall yet
let columns = [];
let sentinel = null;
let moreObserver = null;

async function loadWall() {
    let items;
    try {
        const res = await fetch(wall.dataset.manifest, { cache: 'no-cache' });
        if (!res.ok) throw new Error(res.status + ' ' + res.statusText);
        items = (await res.json()).items;
        if (!Array.isArray(items)) throw new Error('no items');
    } catch (err) {
        console.warn('[gallery] could not load ' + wall.dataset.manifest, err);
        wallMessage('The gallery could not be loaded.');
        return;
    }
    if (!items.length) {
        wallMessage('No photos yet.');
        return;
    }
    pending = shuffle(items.slice());
    layoutWall();
    if ('ResizeObserver' in window) new ResizeObserver(layoutWall).observe(wall);
    else window.addEventListener('resize', layoutWall);
    sentinel = document.createElement('div');
    sentinel.className = 'gallery-sentinel';
    wall.after(sentinel);
    if ('IntersectionObserver' in window) {
        moreObserver = new IntersectionObserver((entries) => {
            if (entries.some((e) => e.isIntersecting)) addCards();
        }, { rootMargin: '0px 0px ' + AHEAD + 'px 0px' });
        moreObserver.observe(sentinel);
    }
    addCards();
}

function wallMessage(text) {
    const p = document.createElement('p');
    p.className = 'gallery-intro';
    p.textContent = text;
    wall.replaceChildren(p);
}

// Fisher-Yates: a new order on every visit.
function shuffle(a) {
    for (let i = a.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
}

// Add the next few cards, and keep going while the bottom of the wall is still near the viewport.
function addCards() {
    if (!pending.length) return;
    for (const item of pending.splice(0, BATCH)) {
        let card;
        try {
            card = createCard(item);
        } catch (err) {
            console.warn('[gallery] skipping a malformed item', item, err);
            continue;
        }
        shown.push(card);
        placeCard(card);
        if (has3D) addInteractive(card);
    }
    if (!pending.length) {
        if (moreObserver) moreObserver.disconnect();
        sentinel.remove();
        return;
    }
    if (!moreObserver) {
        addCards();
        return;
    }
    requestAnimationFrame(() => {
        if (sentinel.getBoundingClientRect().top < window.innerHeight + AHEAD) addCards();
    });
}

function createCard(item) {
    const dir = item.dir || '';
    const { width, height } = item.photo;
    const v = item.view;
    const card = document.createElement('figure');
    card.className = 'gallery-card';
    card.style.setProperty('--ar', (width / height).toFixed(4));
    Object.assign(card.dataset, {
        splat: dir + item.splat,
        viewDistance: v.distance,
        viewFocal: v.focal,
        viewCenter: v.center.join(' '),
        viewPivot: v.pivot.join(' '),
        viewUp: v.up.join(' '),
        colorSpace: item.colorSpace || 'srgb',
        place: item.place || '',
    });

    const media = document.createElement('div');
    media.className = 'gallery-media';
    const img = document.createElement('img');
    img.loading = 'lazy';
    img.decoding = 'async';
    img.width = width;
    img.height = height;
    img.alt = ['Photo', item.place && 'from ' + item.place, item.dateText && 'on ' + item.dateText]
        .filter(Boolean).join(' ');
    img.sizes = PHOTO_SIZES;
    img.srcset = dir + item.photo.small + ' 800w, ' + dir + item.photo.src + ' 1600w';
    img.src = dir + item.photo.src;
    const reveal = () => card.classList.add('is-shown');
    if (img.complete && img.naturalWidth) reveal();
    else {
        img.addEventListener('load', reveal, { once: true });
        img.addEventListener('error', reveal, { once: true });
    }
    media.appendChild(img);

    const caption = document.createElement('figcaption');
    caption.className = 'gallery-caption';
    const meta = document.createElement('p');
    meta.className = 'gallery-meta';
    if (item.dateText) {
        const time = document.createElement('time');
        if (item.date) time.dateTime = item.date;
        time.textContent = item.dateText;
        meta.appendChild(time);
    }
    if (item.place) {
        const place = document.createElement('span');
        place.textContent = item.place;
        meta.appendChild(place);
    }
    caption.appendChild(meta);
    card.append(media, caption);
    return card;
}

function addInteractive(card) {
    const state = setupCard(card);
    states.push(state);
    byMedia.set(state.media, state);
    if (visibility) visibility.observe(state.media);
    if (states.length === 1) warmSoon();
}

// Columns as wide as fit, at least COLUMN_MIN each, up to three.
function columnCount() {
    const cs = getComputedStyle(wall);
    const width = wall.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    const gap = parseFloat(cs.columnGap) || 0;
    return clamp(Math.floor((width + gap) / (COLUMN_MIN + gap)), 1, 3);
}

// Rebuild the columns when their number changes, keeping the cards in their order.
function layoutWall() {
    const n = columnCount();
    if (n === columns.length) return;
    columns = Array.from({ length: n }, () => {
        const column = document.createElement('div');
        column.className = 'gallery-column';
        return column;
    });
    wall.replaceChildren(...columns);
    for (const card of shown) placeCard(card);
}

// Masonry: each card goes to the bottom of the shortest column.
function placeCard(card) {
    let best = columns[0];
    let bestHeight = Infinity;
    for (const column of columns) {
        const h = column.offsetHeight;
        if (h < bestHeight - 1) {
            best = column;
            bestHeight = h;
        }
    }
    best.appendChild(card);
}

if (wall) loadWall();
