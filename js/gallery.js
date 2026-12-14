/*!
 * Gallery: photos that dissolve into their 3D Gaussian splat reconstructions.
 *
 * Every .gallery-card[data-splat] pairs a photo with the splat reconstructed from
 * it.  The splat is in the reconstruction's camera frame: the input view looks
 * from the +x axis at the origin, +z up and +y right.  The data-view-* values
 * (fitted by tools/gallery_item.py) give an off-axis pinhole camera whose first
 * frame lands on the photo, so the transition only has to swap pixels: the
 * surroundings fade to black and the object crossfades from photo to splat.
 * After that the object follows the pointer and can be dragged around.
 *
 * One WebGL renderer (three.js + Spark, https://sparkjs.dev) is shared by all
 * cards and moves into whichever card is being looked at.
 */

const MAX_DPR = 2;
const BLEND_IN = 1.4;         // s, photo -> 3D
const BLEND_OUT = 0.9;        // s, 3D -> photo
const ENGAGE_IN = 0.7;        // s, hand the pose over to the pointer
const ENGAGE_OUT = 0.45;      // s, settle back onto the photo's viewpoint
const MAX_YAW = rad(28);      // look-around range while hovering
const MAX_PITCH = rad(9);
const DRAG_YAW = rad(220);    // turn for a drag across the whole card
const KEY_YAW = rad(15);
const SWAY_YAW = rad(16);     // idle sway when there is no hovering pointer
const SWAY_PERIOD = 7;        // s
const ZOOM_OUT = 0.05;        // breathing room while the object turns
const MAX_CACHED = window.matchMedia('(hover: none)').matches ? 2 : 3;  // reconstructions kept in memory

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
// gallery.html?align holds a 50/50 crossfade on black: a misfit view shows up as ghosting.
const ALIGN_CHECK = new URLSearchParams(window.location.search).has('align');
const MAX_BLEND = ALIGN_CHECK ? 0.675 : 1;

const states = 'WebGL2RenderingContext' in window
    ? Array.from(document.querySelectorAll('.gallery-card[data-splat]'), setupCard)
    : [];
if (!states.length) document.documentElement.classList.add('gallery-no-3d');
const byMedia = new Map(states.map((s) => [s.media, s]));
const cache = [];             // cards holding a loaded splat, most recently used last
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

function approach(value, target, dt, tau) {
    return target + (value - target) * Math.exp(-dt / tau);
}

function wrapAngle(a) {
    return a - 2 * Math.PI * Math.round(a / (2 * Math.PI));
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
    const up = normalize(numbers(d.viewUp, 3, [0, 0, 1]));
    // the object tilts about the horizontal image axis that is level with the ground
    let side = [0, up[2], -up[1]];  // up x (+x)
    side = Math.hypot(...side) < 0.25 ? [0, 1, 0] : normalize(side);
    return {
        splat: d.splat,
        distance: Number(d.viewDistance) || 3,
        focal: Number(d.viewFocal) || 1.5,
        center: numbers(d.viewCenter, 2, [0.5, 0.5]),
        pivot: numbers(d.viewPivot, 3, [0, 0, 0]),
        up,
        side,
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
    const progress = document.createElement('span');
    progress.className = 'gallery-progress';
    const bar = document.createElement('span');
    progress.appendChild(bar);
    media.append(badge, progress);
    if (img) img.draggable = false;
    media.tabIndex = 0;
    media.setAttribute('role', 'button');
    media.setAttribute('aria-pressed', 'false');
    const title = card.querySelector('h4');
    media.setAttribute('aria-label', 'Show ' + (title ? title.textContent.trim() : 'this photo') + ' in 3D');

    const state = {
        card, media, badge, bar,
        view: readView(card),
        mesh: null, loading: null, failed: false,
        active: false, via: null,           // 'mouse' | 'touch' | 'keyboard'
        ready: false, threeD: false, wasMoving: false, redraw: false,
        blend: 0, engage: 0, settle: ENGAGE_OUT,
        yaw: 0, pitch: 0, targetYaw: 0, targetPitch: 0,
        dragYaw: 0, dragging: false, lastX: 0, lastDrag: 0, press: null,
        swayAmp: 0, swayPhase: 0,
    };

    media.addEventListener('pointerenter', (e) => {
        if (e.pointerType !== 'mouse') return;
        aim(state, e);
        activate(state, 'mouse');
    });
    media.addEventListener('pointerleave', (e) => {
        if (e.pointerType === 'mouse' && !state.dragging) deactivate(state);
    });
    media.addEventListener('pointermove', (e) => onPointerMove(state, e));
    media.addEventListener('pointerdown', (e) => onPointerDown(state, e));
    media.addEventListener('pointerup', (e) => onPointerUp(state, e));
    media.addEventListener('pointercancel', () => {
        state.press = null;
        endDrag(state);
    });
    media.addEventListener('keydown', (e) => onKey(state, e));
    media.addEventListener('blur', () => {
        if (state.via === 'keyboard') deactivate(state);
    });
    return state;
}

/* ------------------------------------------------------------------ input */

function aim(state, e) {
    const r = state.media.getBoundingClientRect();
    const px = clamp((e.clientX - r.left) / r.width, 0, 1);
    const py = clamp((e.clientY - r.top) / r.height, 0, 1);
    // the object turns to face the pointer
    state.targetYaw = (px - 0.5) * 2 * MAX_YAW;
    state.targetPitch = (py - 0.5) * 2 * MAX_PITCH;
    requestFrame();
}

function onPointerDown(state, e) {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    state.press = { id: e.pointerId, x: e.clientX, y: e.clientY, t: performance.now(), moved: false };
    state.lastX = e.clientX;
    if (state.active && state.blend >= 1) {
        state.dragging = true;
        if (e.pointerType === 'mouse') state.media.setPointerCapture(e.pointerId);
        state.card.classList.add('is-dragging');
    }
    if (e.pointerType === 'mouse') e.preventDefault();
}

function onPointerMove(state, e) {
    const press = state.press;
    if (press && press.id === e.pointerId && Math.hypot(e.clientX - press.x, e.clientY - press.y) > 8) {
        press.moved = true;
    }
    if (state.dragging) {
        state.dragYaw += (e.clientX - state.lastX) / (state.media.clientWidth || 1) * DRAG_YAW;
        state.lastX = e.clientX;
        state.lastDrag = performance.now();
        requestFrame();
    } else if (e.pointerType === 'mouse') {
        aim(state, e);
    }
}

function onPointerUp(state, e) {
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
    if (!state.dragging) return;
    state.dragging = false;
    state.card.classList.remove('is-dragging');
}

function onKey(state, e) {
    if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        if (state.active) deactivate(state);
        else activate(state, 'keyboard');
    } else if (e.key === 'Escape') {
        deactivate(state);
    } else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && state.active) {
        e.preventDefault();
        state.dragYaw += e.key === 'ArrowRight' ? KEY_YAW : -KEY_YAW;
        state.lastDrag = performance.now();
        requestFrame();
    }
}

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
if (visibility) states.forEach((s) => visibility.observe(s.media));

/* ------------------------------------------------------------------ state */

function activate(state, via) {
    if (state.failed) return;
    for (const other of states) {
        if (other !== state && other.active) deactivate(other);
    }
    state.active = true;
    state.via = via;
    if (via !== 'mouse') {
        state.targetYaw = 0;
        state.targetPitch = 0;
    }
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
    endDrag(state);
    // turn back the short way, taking longer the further it has to go
    state.dragYaw = wrapAngle(state.yaw + state.dragYaw) - state.yaw;
    state.settle = ENGAGE_OUT * (1 + Math.abs(state.yaw + state.dragYaw) / Math.PI);
    state.card.classList.remove('is-active');
    state.media.setAttribute('aria-pressed', 'false');
    requestFrame();
}

function setThreeD(state, on) {
    if (state.threeD === on) return;
    state.threeD = on;
    state.card.classList.toggle('is-3d', on);
    if (engine && live === state) engine.canvas.style.visibility = on ? 'visible' : 'hidden';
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
    const pivot = new THREE.Group();
    scene.add(pivot);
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
        THREE, SPARK, renderer, canvas, canvasSpace, spark, scene, pivot, camera, target, uniforms,
        overlay, overlayCamera: new THREE.Camera(), resizer,
        axisUp: new THREE.Vector3(), axisSide: new THREE.Vector3(),
        qYaw: new THREE.Quaternion(), qPitch: new THREE.Quaternion(),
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
    engine.pivot.clear();
    engine.pivot.position.fromArray(view.pivot);
    engine.pivot.quaternion.identity();
    mesh.position.fromArray(view.pivot).multiplyScalar(-1);
    engine.pivot.add(mesh);
    engine.axisUp.fromArray(view.up);
    engine.axisSide.fromArray(view.side);

    const camera = engine.camera;
    camera.position.set(view.distance, 0, 0);
    camera.up.set(0, 0, 1);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();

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
    state.dragYaw = 0;
    state.ready = false;
    setThreeD(state, false);
}

function fitCanvas(state) {
    const r = state.media.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    const w = Math.max(2, Math.round(r.width * dpr));
    const h = Math.max(2, Math.round(r.height * dpr));
    if (engine.canvas.width !== w || engine.canvas.height !== h) {
        engine.renderer.setSize(w, h, false);
        engine.target.setSize(w, h);
        state.redraw = true;
    }
    const [cx, cy] = state.view.center;
    const u = engine.uniforms;
    u.uCenter.value.set(cx, 1 - cy);
    u.uAspect.value.set(w / h, 1);
    u.uRadius.value = Math.max(
        Math.hypot(cx * w / h, cy), Math.hypot((1 - cx) * w / h, cy),
        Math.hypot(cx * w / h, 1 - cy), Math.hypot((1 - cx) * w / h, 1 - cy));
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
    if (moving) requestFrame();
    else lastTime = 0;
}

// Advance the transition and the pose of a ready card; true while anything is still changing.
function step(state, dt) {
    const blendTarget = state.active ? MAX_BLEND : 0;
    if (state.active) {
        if (state.ready) state.blend = Math.min(MAX_BLEND, state.blend + dt / BLEND_IN);
        if (state.blend >= 1) state.engage = Math.min(1, state.engage + dt / ENGAGE_IN);
    } else {
        state.engage = Math.max(0, state.engage - dt / state.settle);
        if (state.engage < 0.3) state.blend = Math.max(0, state.blend - dt / BLEND_OUT);
        if (state.blend === 0) state.dragYaw = 0;
    }
    setThreeD(state, state.blend > 0);

    state.yaw = approach(state.yaw, state.targetYaw, dt, 0.25);
    state.pitch = approach(state.pitch, state.targetPitch, dt, 0.25);

    // with no pointer to follow, sway gently to show that the photo is 3D
    const idle = state.active && state.via !== 'mouse' && !state.dragging &&
        performance.now() - state.lastDrag > 1500 && !reducedMotion;
    state.swayAmp = idle ? Math.min(1, state.swayAmp + dt / 2.5) : Math.max(0, state.swayAmp - dt / 0.4);
    state.swayPhase = (state.swayPhase + dt / SWAY_PERIOD) % 1;

    const engageTarget = state.active && state.blend >= 1 ? 1 : 0;
    return state.blend !== blendTarget || state.engage !== engageTarget || state.swayAmp > 0 || state.dragging ||
        Math.abs(state.yaw - state.targetYaw) > 1e-4 || Math.abs(state.pitch - state.targetPitch) > 1e-4;
}

function render(state) {
    const { renderer, camera, target, uniforms, pivot } = engine;
    const view = state.view;
    const e = smooth(state.engage);
    const sway = state.swayAmp * SWAY_YAW * Math.sin(2 * Math.PI * state.swayPhase);
    engine.qYaw.setFromAxisAngle(engine.axisUp, e * (state.yaw + state.dragYaw + sway));
    engine.qPitch.setFromAxisAngle(engine.axisSide, e * state.pitch);
    pivot.quaternion.multiplyQuaternions(engine.qPitch, engine.qYaw);

    // the input viewpoint, off-axis so that the origin lands at view.center
    const w = engine.canvas.width;
    const h = engine.canvas.height;
    const [cx, cy] = view.center;
    const f = view.focal * (1 - ZOOM_OUT * e);
    const n = camera.near;
    const aspect = w / h;
    camera.projectionMatrix.makePerspective(
        -n * cx * aspect / f, n * (1 - cx) * aspect / f, n * cy / f, -n * (1 - cy) / f, n, camera.far);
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
if (states.length) {
    const warm = () => loadLibs().catch(() => {});
    window.addEventListener('load', () => {
        if ('requestIdleCallback' in window) window.requestIdleCallback(warm, { timeout: 3000 });
        else setTimeout(warm, 1500);
    }, { once: true });
}
