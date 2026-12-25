// The stage: whoever is sitting, lit like a studio, and a camera that goes round them.
// Raw WebGL 2, so the page needs nothing from the network. The figure faces +Y and up is +Z.

const SIDE = 32, DEEP = 12;         // squares across a face, and how many marks any one of them can hold

const V = `#version 300 es
in vec3 pos; in vec3 nor; in vec4 paint; in float region; in float glow; in vec3 rest;
uniform mat4 seen, lit;
out vec3 at; out vec3 n; out vec3 still; out vec4 colour; out vec4 inLight; out float lift; flat out int part;
void main() {
  at = pos; n = nor; still = rest; colour = paint; lift = glow; part = int(region + 0.5);
  inLight = lit * vec4(pos + nor * 0.0016, 1.0);
  gl_Position = seen * vec4(pos, 1.0);
}`;

const F = `#version 300 es
precision highp float; precision highp int; precision highp sampler2DShadow; precision highp sampler2D; precision highp usampler2D;
in vec3 at; in vec3 n; in vec3 still; in vec4 colour; in vec4 inLight; in float lift; flat in int part;
uniform sampler2DShadow dark;
uniform vec3 eye, keyWay, keyLight, fillWay, fillLight, rimWay, rimLight, sky, ground, accent, iris, stripe;
uniform vec3 balls[2]; uniform vec3 gaze; uniform float ball, clay, soft;
uniform sampler2D marks; uniform usampler2D cells; uniform vec4 area; uniform vec3 freckle, crease;
uniform int kind[24];              // what each region is made of: 0 cloth, 1 skin, 2 eye, 3 hair, 4 rubber, 5 lips, 6 metal and polish, 7 curls, 8 stripes, 9 the inside of a mouth, 10 teeth
out vec4 seenAs;
vec3 light(vec3 c) { return pow(c, vec3(2.2)); }
float hash(vec2 p) { return fract(sin(dot(p, vec2(41.7, 289.3))) * 43758.5); }
float strand(float turn, float along) {          // hair runs down from the crown: noise round the head, drawn out along it
  vec2 p = vec2(turn, along), i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
/** How much freckle there is here and how much crease: the marks modelgen.complexion lists, found by the square of the face they are in. */
vec2 marked(vec3 p) {
  vec2 sum = vec2(0.0), g = (p.xz - area.xy) * area.zw;
  float px = 0.6 * length(fwidth(p));
  if (min(g.x, g.y) < 0.0 || max(g.x, g.y) >= ${SIDE}.0) return sum;
  for (int i = 0; i < ${DEEP}; i++) {
    int m = int(texelFetch(cells, ivec2(int(g.x) * ${DEEP} + i, int(g.y)), 0).r) - 1; if (m < 0) break;
    vec4 a = texelFetch(marks, ivec2(0, m), 0), b = texelFetch(marks, ivec2(1, m), 0);
    vec3 along = b.xyz - a.xyz, off = p - a.xyz;
    float r = max(a.w, px), t = clamp((1.45 - length(off - along * clamp(dot(off, along) / max(dot(along, along), 1e-12), 0.0, 1.0)) / r) / 0.95, 0.0, 1.0), much = abs(b.w) * a.w / r * t * t * (3.0 - 2.0 * t);
    if (b.w > 0.0) sum.x = max(sum.x, much); else sum.y = max(sum.y, much);
  }
  return sum;
}
float shade() {
  vec3 p = inLight.xyz / inLight.w * 0.5 + 0.5;
  if (p.z > 1.0 || min(p.x, p.y) < 0.012 || max(p.x, p.y) > 0.988) return 1.0;
  float sum = 0.0, turn = 6.2832 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  for (int i = 0; i < 24; i++) {
    float a = float(i) * 2.39996 + turn, r = sqrt((float(i) + 0.5) / 24.0) * soft;
    sum += texture(dark, vec3(p.xy + r * vec2(cos(a), sin(a)), p.z - 0.0012));
  }
  return sum / 24.0;
}
void main() {
  int made = kind[part];
  vec3 N = normalize(n), E = normalize(eye - at), base = light(colour.rgb);
  float open = colour.a, gloss = 0.05, tight = 12.0, inner = made == 1 || made == 5 ? 1.0 : 0.0;
  if (clay > 0.5) {
    base = made == 2 ? vec3(0.60) : made == 3 || made == 7 ? vec3(0.27, 0.262, 0.255) : made == 1 ? vec3(0.47, 0.44, 0.415) : made == 5 ? vec3(0.43, 0.40, 0.375) : made == 9 ? vec3(0.05, 0.045, 0.04) : made == 10 ? vec3(0.62, 0.60, 0.57) : vec3(0.36, 0.345, 0.33);
    inner = 0.0; gloss = 0.06; tight = 16.0;
  } else if (made == 1) {
    gloss = 0.10; tight = 22.0;
    vec2 m = marked(still); base = mix(mix(base, freckle, m.x), crease, m.y);
  }
  else if (made == 9) { gloss = 0.0; }
  else if (made == 10) { gloss = 0.22; tight = 50.0; }
  else if (made == 5) { gloss = 0.16; tight = 34.0; }
  else if (made == 4) { gloss = 0.22; tight = 30.0; }
  else if (made == 6) { gloss = 0.55; tight = 60.0; }
  else if (made == 0) { gloss = 0.0; }
  if (made == 3 && clay < 0.5) {
    vec3 c = (balls[0] + balls[1]) * 0.5 - vec3(0.0, 5.0 * ball, 0.0), d = (at - c) / ball;
    float turn = atan(d.x, d.y), fine = strand(turn * 34.0, d.z * 0.7), broad = strand(turn * 9.0 + 3.0, d.z * 0.4 + 7.0);
    base *= 0.62 + 0.44 * fine + 0.32 * broad;
  }
  if (made == 8) {                 // a jersey: how open it is says which stripe this is, in twentieths (modelgen.parts.stuff.stripes)
    float which = open * 20.0, wave = 0.5 - 0.5 * cos(which * 6.2831853), soft_ = 0.06 + 1.5 * fwidth(which);
    if (clay < 0.5) base = mix(base, stripe, smoothstep(0.62 - soft_, 0.62 + soft_, wave) * step(1.75, which) * step(which, 16.0));
    open = 1.0; gloss = 0.0;
  }
  if (made == 7 && clay < 0.5) {   // coils: how near the middle of the nearest one
    vec3 p = at / ball * 1.7, i = floor(p); float near = 1.0;
    for (int k = 0; k < 27; k++) { vec3 o = vec3(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1), c = i + o; near = min(near, distance(p, c + vec3(hash(c.xy + c.z), hash(c.yz + 7.0 + c.x), hash(c.zx + 13.0 + c.y)))); }
    base *= 1.45 - 1.15 * near;
  }
  float glint = 0.0;
  if (made == 2) {                 // drawn on the ball itself, so it stays round and can look about
    vec3 c = distance(at, balls[0]) < distance(at, balls[1]) ? balls[0] : balls[1];
    vec3 d = normalize(at - c);
    N = d;
    float ahead = dot(d, gaze), far = length(d - gaze * ahead) / 0.50 + (ahead < 0.0 ? 9.0 : 0.0), px = fwidth(far) + 0.02;
    vec3 ring = clay > 0.5 ? vec3(0.17) : iris;
    float spoke = 0.5 + 0.5 * sin(atan(dot(d, vec3(0, 0, 1)), d.x) * 26.0);
    vec3 inside = mix(ring, min(ring * 2.3 + 0.01, vec3(1)), smoothstep(0.42, 0.62, far) * (1.0 - smoothstep(0.70, 0.88, far)) * (0.45 + 0.4 * spoke));
    inside *= mix(1.0, 0.35, smoothstep(0.80, 0.98, far));
    inside = mix(vec3(0.004), inside, smoothstep(0.44 - px, 0.44 + px, far));
    base = mix(inside, base, smoothstep(1.0 - px, 1.0 + px, far));
    vec3 up = normalize(vec3(0, 0, 1) - gaze * gaze.z), side = cross(up, gaze);
    vec2 g = vec2(dot(d, side) + 0.15, dot(d, up) - 0.17);
    glint = 1.0 - smoothstep(0.075, 0.105, length(g));
    open = mix(1.0, 0.40, smoothstep(0.05, 0.42, d.z)) * mix(1.0, 0.7, smoothstep(0.35, 0.8, abs(d.x)));
    gloss = 0.22; tight = 90.0; inner = 0.4;
  }
  float key = dot(N, keyWay), bright = max(key, 0.0), shadow = key > -0.25 ? shade() : 0.0;
  // Light goes a little way round inside skin, and the red of it furthest.
  vec3 round_ = clamp((vec3(key) + vec3(0.30, 0.12, 0.08) * inner) / (1.0 + 0.2 * inner), 0.0, 1.0);
  vec3 through = mix(vec3(shadow), pow(vec3(shadow), vec3(0.72, 1.0, 1.06)), inner);
  vec3 sum = keyLight * round_ * through * mix(1.0, open, 0.35);
  sum += fillLight * max(dot(N, fillWay) * 0.6 + 0.4, 0.0) * open;
  sum += mix(ground, sky, N.z * 0.5 + 0.5) * open * open;
  float edge = pow(1.0 - max(dot(N, E), 0.0), 3.0);
  vec3 c = base * sum + rimLight * max(dot(N, rimWay), 0.0) * edge * open * (made == 0 ? 0.9 : 0.6) * (0.12 + base);
  vec3 H = normalize(keyWay + E);
  c += keyLight * shadow * bright * gloss * pow(max(dot(N, H), 0.0), tight) + sky * gloss * edge * open;
  c += glint * vec3(0.95, 0.97, 1.0) * (0.35 + 0.65 * open);
  c = mix(c, accent * (0.35 + 0.8 * dot(c, vec3(0.3, 0.5, 0.2))) + c * 0.35, 0.62 * lift);
  c = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
  seenAs = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
}`;

const DV = `#version 300 es
in vec3 pos; uniform mat4 lit; void main() { gl_Position = lit * vec4(pos, 1.0); }`;
const DF = `#version 300 es
precision mediump float; void main() {}`;
const GV = `#version 300 es
in vec2 q; uniform mat4 seen; uniform vec3 mid; uniform float wide; out vec2 p; void main() { p = q; gl_Position = seen * vec4(mid + vec3(q * wide, 0.0), 1.0); }`;
const GF = `#version 300 es
precision highp float; in vec2 p; uniform float deep; out vec4 c;
void main() { float r = length(p * vec2(0.8, 1.0)); c = vec4(0.0, 0.0, 0.0, deep * (0.75 * exp(-r * r * 14.0) + 0.25 * exp(-r * r * 4.0)) * smoothstep(1.0, 0.6, r)); }`;

const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => mul(a, 1 / (Math.hypot(...a) || 1));
const mix = (a, b, t) => a + (b - a) * t;

function times(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
}
function lookAt(from, to, up = [0, 0, 1]) {
  const f = unit(sub(to, from)), s = unit(cross(f, up)), u = cross(s, f);
  return { f, s, u, m: new Float32Array([s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0, -dot(s, from), -dot(u, from), dot(f, from), 1]) };
}
const lens = (fov, wide, near, far) => { const t = 1 / Math.tan(fov / 2); return new Float32Array([t / wide, 0, 0, 0, 0, t, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0]); };
const box = (w, near, far) => new Float32Array([1 / w, 0, 0, 0, 0, 1 / w, 0, 0, 0, 0, -2 / (far - near), 0, 0, 0, -(far + near) / (far - near), 1]);

const LIGHTS = {
  day: { key: [-0.75, 0.80, 0.95], keyLight: [1.02, 0.95, 0.85], fill: [0.9, 0.6, 0.1], fillLight: [0.13, 0.16, 0.20], rim: [0.55, -0.85, 0.5], rimLight: [0.9, 1.0, 1.1], sky: [0.20, 0.24, 0.29], ground: [0.13, 0.11, 0.09], floor: 0.34 },
  dusk: { key: [-0.80, 0.85, 0.12], keyLight: [1.15, 0.66, 0.31], fill: [0.9, 0.3, 0.5], fillLight: [0.04, 0.07, 0.14], rim: [0.6, -0.8, 0.6], rimLight: [0.5, 0.8, 1.5], sky: [0.05, 0.075, 0.14], ground: [0.07, 0.045, 0.03], floor: 0.55 },
};
const MADE = { cloth: 0, skin: 1, eye: 2, hair: 3, rubber: 4, lips: 5, metal: 6, curls: 7, stripes: 8, inside: 9, teeth: 10 };

// For a picture of what somebody has on: how high to look and from how far, as shares of the way up to the chin.
const CLOTHES = { top: [0.71, 1.62], over: [0.62, 2.10], bottom: [0.36, 1.85], shoes: [0.12, 0.86] };

/** The mesh plan everybody in one dress shares. */
export class Plan {
  constructor(head, a) {
    Object.assign(this, head, a);
    this.kinds = new Int32Array(24);
    this.made.forEach((m, i) => { this.kinds[i] = MADE[m] || 0; });
    this.regionOf = Float32Array.from(this.region);
    this.shut = new Int32Array(this.points).fill(-1);
    this.lids.forEach((v, i) => { this.shut[v] = i; });
  }
}

/** One person on the stage. Given new points they glide there. */
export class Sitter {
  constructor(stage, plan) {
    this.stage = stage; this.plan = plan;
    const n = plan.vertex.length, gl = stage.gl;
    this.now = null; this.goal = null; this.spots = null; this.goalSpots = null;
    this.pos = new Float32Array(n * 3); this.nor = new Float32Array(n * 3); this.sum = new Float32Array(plan.groups * 3);
    this.glow = new Float32Array(n); this.lidded = 0; this.moving = true;
    this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    this.buffers = {};
    const given = (name, place, size, data, how, type = gl.FLOAT, unitary = false) => {
      const b = this.buffers[name] = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, how);
      gl.enableVertexAttribArray(place); gl.vertexAttribPointer(place, size, type, unitary, 0, 0);
    };
    given('pos', 0, 3, this.pos, gl.DYNAMIC_DRAW); given('nor', 1, 3, this.nor, gl.DYNAMIC_DRAW);
    given('paint', 2, 4, new Uint8Array(n * 4), gl.DYNAMIC_DRAW, gl.UNSIGNED_BYTE, true);
    given('region', 3, 1, plan.regionOf, gl.STATIC_DRAW); given('glow', 4, 1, this.glow, gl.DYNAMIC_DRAW);
    given('rest', 5, 3, new Float32Array(n * 3), gl.DYNAMIC_DRAW);
    this.marks = gl.createTexture(); this.cells = gl.createTexture(); this.area = [0, 0, 0, 0];
    this.index = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.index);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, plan.triangles, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
  }
  give({ points, still, marks, paint, blink }, spots, snap = false) {
    this.goal = points; this.still = still; this.blink = blink; this.goalSpots = spots; this.moving = true;
    if (snap || !this.now) { this.now = Float32Array.from(points); this.spots = structuredClone(spots); }
    const gl = this.stage.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.paint); gl.bufferSubData(gl.ARRAY_BUFFER, 0, paint);
    const { vertex } = this.plan, rest = new Float32Array(vertex.length * 3);
    for (let i = 0; i < vertex.length; i++) for (let q = 0; q < 3; q++) rest[i * 3 + q] = still[vertex[i] * 3 + q];
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.rest); gl.bufferSubData(gl.ARRAY_BUFFER, 0, rest);
    this.mark(marks);
  }
  /** Freckles and creases, eight numbers each: one end, the other, thickness, strength. Sorted into the squares of the face they touch, so that a pixel asks only a few. */
  mark(all) {
    const n = all.length / 8, list = new Float32Array(Math.max(1, n) * 8), cells = new Uint8Array(SIDE * SIDE * DEEP);
    let [x0, z0, x1, z1] = [Infinity, Infinity, -Infinity, -Infinity];
    const spans = Array.from({ length: n }, (_, i) => {
      const m = all.subarray(i * 8, i * 8 + 8), r = 1.6 * m[6] + 0.0004, s = [Math.min(m[0], m[3]) - r, Math.min(m[2], m[5]) - r, Math.max(m[0], m[3]) + r, Math.max(m[2], m[5]) + r];
      list.set([m[0], m[1], m[2], m[6], m[3], m[4], m[5], m[7]], i * 8);
      x0 = Math.min(x0, s[0]); z0 = Math.min(z0, s[1]); x1 = Math.max(x1, s[2]); z1 = Math.max(z1, s[3]); return s;
    });
    this.area = n ? [x0, z0, SIDE / (x1 - x0), SIDE / (z1 - z0)] : [0, 0, 0, 0];
    spans.forEach((s, i) => {
      const [a, b, c, d] = [(s[0] - x0) * this.area[2], (s[1] - z0) * this.area[3], (s[2] - x0) * this.area[2], (s[3] - z0) * this.area[3]].map((v) => Math.min(SIDE - 1, Math.floor(v)));
      for (let w = b; w <= d; w++) for (let u = a; u <= c; u++) { const at = (w * SIDE + u) * DEEP, free = cells.subarray(at, at + DEEP).indexOf(0); if (free >= 0) cells[at + free] = i + 1; }
    });
    const gl = this.stage.gl, put = (t, ...how) => {
      gl.bindTexture(gl.TEXTURE_2D, t); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.texImage2D(gl.TEXTURE_2D, 0, ...how);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    };
    put(this.marks, gl.RGBA32F, 2, Math.max(1, n), 0, gl.RGBA, gl.FLOAT, list);
    put(this.cells, gl.R8UI, SIDE * DEEP, SIDE, 0, gl.RED_INTEGER, gl.UNSIGNED_BYTE, cells);
  }
  light(felt, much) {               // which points a control reaches, 0..255 each, or nothing
    const { vertex } = this.plan, g = this.glow;
    for (let i = 0; i < g.length; i++) g[i] = felt ? much * felt[vertex[i]] / 255 : 0;
    const gl = this.stage.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.glow); gl.bufferSubData(gl.ARRAY_BUFFER, 0, g);
  }
  step(share, lidded) {
    if (!this.now) return;
    if (!this.moving && lidded === this.lidded) return;
    let left = 0;
    const a = this.now, b = this.goal;
    for (let i = 0; i < a.length; i++) { const d = b[i] - a[i]; a[i] += d * share; left = Math.max(left, Math.abs(d)); }
    for (const k in this.goalSpots) {
      const g = this.goalSpots[k];
      if (Array.isArray(g)) for (let q = 0; q < 3; q++) this.spots[k][q] += (g[q] - this.spots[k][q]) * share;
      else this.spots[k] += (g - this.spots[k]) * share;
    }
    this.moving = left > 2e-6; this.lidded = lidded;
    this.place(lidded);
  }
  place(t) {
    const { vertex, smooth, triangles, shut, lids } = this.plan, p = this.pos, a = this.now, s = this.sum, n = this.nor, half = lids.length * 3;
    for (let i = 0; i < vertex.length; i++) {
      const v = vertex[i] * 3, o = i * 3;
      p[o] = a[v]; p[o + 1] = a[v + 1]; p[o + 2] = a[v + 2];
      const l = t > 0 ? shut[vertex[i]] : -1;
      if (l >= 0) for (let q = 0; q < 3; q++) {          // through half shut to shut, along a curve: a lid goes round the eye
        const h = this.blink[l * 3 + q] - this.goal[v + q], c = this.blink[half + l * 3 + q] - this.goal[v + q];
        p[o + q] += t * (4 * h - c) + t * t * (2 * c - 4 * h);
      }
    }
    s.fill(0);
    for (let i = 0; i < triangles.length; i += 3) {
      const a = triangles[i], b = triangles[i + 1], c = triangles[i + 2], A = a * 3, B = b * 3, C = c * 3;
      const ux = p[B] - p[A], uy = p[B + 1] - p[A + 1], uz = p[B + 2] - p[A + 2], vx = p[C] - p[A], vy = p[C + 1] - p[A + 1], vz = p[C + 2] - p[A + 2];
      const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
      for (const k of [smooth[a] * 3, smooth[b] * 3, smooth[c] * 3]) { s[k] += x; s[k + 1] += y; s[k + 2] += z; }
    }
    for (let i = 0; i < smooth.length; i++) {
      const k = smooth[i] * 3, l = Math.hypot(s[k], s[k + 1], s[k + 2]) || 1;
      n[i * 3] = s[k] / l; n[i * 3 + 1] = s[k + 1] / l; n[i * 3 + 2] = s[k + 2] / l;
    }
    const gl = this.stage.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.pos); gl.bufferSubData(gl.ARRAY_BUFFER, 0, p);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.nor); gl.bufferSubData(gl.ARRAY_BUFFER, 0, n);
  }
  /** The point somebody is pointing at: where on the skin, and the nearest one that can be held. */
  under(from, way) {
    const { triangles, vertex, held } = this.plan, p = this.pos;
    let best = Infinity, hit = null;
    for (let i = 0; i < triangles.length; i += 3) {
      const A = triangles[i] * 3, B = triangles[i + 1] * 3, C = triangles[i + 2] * 3;
      const ux = p[B] - p[A], uy = p[B + 1] - p[A + 1], uz = p[B + 2] - p[A + 2], vx = p[C] - p[A], vy = p[C + 1] - p[A + 1], vz = p[C + 2] - p[A + 2];
      const px = way[1] * vz - way[2] * vy, py = way[2] * vx - way[0] * vz, pz = way[0] * vy - way[1] * vx, det = ux * px + uy * py + uz * pz;
      if (det < 1e-12) continue;                       // its back is turned
      const tx = from[0] - p[A], ty = from[1] - p[A + 1], tz = from[2] - p[A + 2], u = (tx * px + ty * py + tz * pz) / det;
      if (u < 0 || u > 1) continue;
      const qx = ty * uz - tz * uy, qy = tz * ux - tx * uz, qz = tx * uy - ty * ux, v = (way[0] * qx + way[1] * qy + way[2] * qz) / det;
      if (v < 0 || u + v > 1) continue;
      const t = (vx * qx + vy * qy + vz * qz) / det;
      if (t > 0 && t < best) { best = t; hit = [i, 1 - u - v, u, v]; }
    }
    if (!hit) return null;
    const corners = [0, 1, 2].map((k) => triangles[hit[0] + k]).map((c, k) => ({ v: vertex[c], near: hit[k + 1], at: [p[c * 3], p[c * 3 + 1], p[c * 3 + 2]] }));
    const holds = corners.filter((c) => held[c.v]).sort((a, b) => b.near - a.near);
    return { at: add(from, mul(way, best)), point: holds.length ? holds[0].v : null, where: holds.length ? holds[0].at : null };
  }
  drop() { const gl = this.stage.gl; Object.values(this.buffers).forEach((b) => gl.deleteBuffer(b)); gl.deleteBuffer(this.index); gl.deleteTexture(this.marks); gl.deleteTexture(this.cells); gl.deleteVertexArray(this.vao); }
}

/** Where a camera should stand for a part of somebody. */
const VIEWS = {
  face: { from: 'between', off: [0, 0.03, -0.035], far: 0.62 }, skull: { from: 'between', off: [0, 0, 0.02], far: 0.72 }, brow: { from: 'brow', off: [0, 0, -0.012], far: 0.36, mid: true },
  eyes: { from: 'between', off: [0, 0.04, -0.004], far: 0.32 }, nose: { from: 'nose', off: [0, 0, 0.012], far: 0.34, mid: true }, cheeks: { from: 'cheek', off: [0, 0, 0], far: 0.44, mid: true },
  wears: { from: 'between', off: [0, 0, 0.004], far: 0.80 }, mouth: { from: 'mouth', off: [0, 0, -0.004], far: 0.32, mid: true }, jaw: { from: 'chin', off: [0, -0.02, 0.022], far: 0.44, mid: true }, ears: { from: 'ear', off: [0, 0.03, 0], far: 0.50, mid: true },
  neck: { from: 'chin', off: [0, -0.04, -0.02], far: 0.52, mid: true },
};

export class Stage {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: true });
    if (!gl) throw new Error('This browser has no WebGL 2, and the turntable needs it.');
    this.main = this.program(V, F, ['pos', 'nor', 'paint', 'region', 'glow', 'rest']);
    this.depth = this.program(DV, DF, ['pos']);
    this.floor = this.program(GV, GF, ['q']);
    this.map = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, this.map);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT32F, 2048, 2048);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    this.frame = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.frame);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.map, 0); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.quad = gl.createVertexArray(); gl.bindVertexArray(this.quad);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0); gl.bindVertexArray(null);
    this.sitter = null; this.nine = []; this.over = -1; this.felt = [1, 1];
    this.eye = { yaw: 0.42, pitch: 0.05, far: 1, view: 'face', aim: null, back: null };
    this.want = { yaw: 0.42, pitch: 0.05, far: 1 };
    this.gaze = [0, 1, 0]; this.looking = null; this.calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.light = 'day'; this.clay = false; this.accent = [0.95, 0.55, 0.08]; this.iris = [0.08, 0.2, 0.26]; this.stripe = [0.05, 0.08, 0.12];
    this.nextBlink = performance.now() + 1800; this.last = performance.now(); this.left = 0;
    this.hot = 0; this.glowing = 0; this.quick = 11;
  }
  program(v, f, names) {
    const gl = this.gl, p = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) {
      const s = gl.createShader(kind); gl.shaderSource(s, text); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    names.forEach((n, i) => gl.bindAttribLocation(p, i, n)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const at = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const u = gl.getActiveUniform(p, i).name; at[u.replace('[0]', '')] = gl.getUniformLocation(p, u); }
    return { p, at };
  }
  view(name) { this.eye.view = name; this.want.far = 1; }
  turnTo(yaw, pitch = 0.05) { const w = Math.PI * 2; this.want.yaw = yaw + Math.round((this.want.yaw - yaw) / w) * w; this.want.pitch = pitch; }
  /** Where the camera means to look, and from how far, for a sitter. */
  aim(sitter, view = this.eye.view) {
    const s = sitter.spots;
    if (view === 'figure') return { at: [0, 0.02, s.top[2] * 0.49], back: s.top[2] * 2.72 };
    if (CLOTHES[view]) { const c = s.chin[2], [mid, back] = CLOTHES[view]; return { at: [0, 0.03 * c, mid * c], back: back * c }; }
    const v = VIEWS[view] || VIEWS.face, k = s.ball / 0.0204, a = s[v.from];
    return { at: [v.mid ? 0 : a[0], a[1] + v.off[1] * k, a[2] + v.off[2] * k], back: v.far * k * 1.72 };
  }
  camera(sitter, wide, { yaw, pitch, far } = this.eye, aim = null) {
    const a = aim || this.aim(sitter), back = a.back * far * Math.max(1, 0.86 / wide);
    const from = add(a.at, mul([-Math.sin(yaw) * Math.cos(pitch), Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch)], back));
    const l = lookAt(from, a.at);
    return { ...l, from, at: a.at, back, wide, fov: 0.42, seen: times(lens(0.42, wide, back * 0.12, back * 6), l.m) };
  }
  /** The line from the eye through a place on the canvas (CSS pixels). */
  ray(x, y, cam = this.cam) {
    const r = this.canvas.getBoundingClientRect(), t = Math.tan(cam.fov / 2);
    const h = r.height - this.left, a = ((x - r.left) / r.width * 2 - 1) * t * cam.wide, b = (1 - (y - r.top) / h * 2) * t;
    return { from: cam.from, way: unit(add(cam.f, add(mul(cam.s, a), mul(cam.u, b)))) };
  }
  under(x, y) { if (!this.cam || !this.sitter?.now) return null; const { from, way } = this.ray(x, y); return this.sitter.under(from, way); }
  /** Where the pointer is on the sheet of glass through `at` that faces the camera. */
  onGlass(x, y, at) { const { from, way } = this.ray(x, y); return add(from, mul(way, dot(sub(at, from), this.cam.f) / dot(way, this.cam.f))); }

  draw(sitter, cam, rect, { floor = false, body = false } = {}) {
    const gl = this.gl, L = LIGHTS[this.light], s = sitter.spots, whole = this.eye.view === 'figure' && floor;
    const all = whole || body;
    const middle = all ? [0, 0, s.top[2] / 2] : add(s.between, [0, 0, -0.03]), reach = all ? s.top[2] * 0.62 : 0.20 * s.ball / 0.0204 + 0.06;
    const way = unit(L.key), lit = times(box(reach, 0.1, 6), lookAt(add(middle, mul(way, 3)), middle).m);
    gl.bindVertexArray(sitter.vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.frame); gl.viewport(0, 0, 2048, 2048); gl.disable(gl.SCISSOR_TEST); gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.5, 3); gl.disable(gl.CULL_FACE);
    gl.useProgram(this.depth.p); gl.uniformMatrix4fv(this.depth.at.lit, false, lit);
    gl.drawElements(gl.TRIANGLES, sitter.plan.triangles.length, gl.UNSIGNED_INT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(...rect); gl.enable(gl.CULL_FACE);
    if (whole) {
      gl.useProgram(this.floor.p); gl.bindVertexArray(this.quad); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.disable(gl.CULL_FACE); gl.depthMask(false);
      gl.uniformMatrix4fv(this.floor.at.seen, false, cam.seen); gl.uniform3f(this.floor.at.mid, 0, 0.05, 0.001); gl.uniform1f(this.floor.at.wide, 0.75); gl.uniform1f(this.floor.at.deep, L.floor);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.disable(gl.BLEND); gl.depthMask(true); gl.enable(gl.CULL_FACE); gl.bindVertexArray(sitter.vao);
    }
    const { p, at } = this.main; gl.useProgram(p);
    gl.uniformMatrix4fv(at.seen, false, cam.seen); gl.uniformMatrix4fv(at.lit, false, lit);
    [this.map, sitter.marks, sitter.cells].forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i([at.dark, at.marks, at.cells][i], i); });
    gl.activeTexture(gl.TEXTURE0); gl.uniform4fv(at.area, sitter.area);
    const gaze = unit(add(sitter.gaze || this.gaze, [0, 0, -Math.tan(s.down * Math.PI / 180)]));      // somebody sad looks at the floor
    for (const [k, v] of Object.entries({ eye: cam.from, keyWay: way, keyLight: L.keyLight, fillWay: unit(L.fill), fillLight: L.fillLight, rimWay: unit(L.rim), rimLight: L.rimLight, sky: L.sky, ground: L.ground, accent: this.accent, iris: sitter.iris || this.iris, stripe: sitter.stripe || this.stripe, gaze, freckle: s.freckle, crease: s.crease })) gl.uniform3fv(at[k], v);
    gl.uniform3fv(at.balls, [...s['eye.R'], ...s['eye.L']]); gl.uniform1f(at.ball, s.ball); gl.uniform1f(at.clay, this.clay ? 1 : 0); gl.uniform1f(at.soft, all ? 0.004 : 0.010);
    gl.uniform1iv(at.kind, sitter.plan.kinds);
    gl.drawElements(gl.TRIANGLES, sitter.plan.triangles.length, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(null);
  }
  fit() {
    const c = this.canvas, k = Math.min(2, devicePixelRatio || 1), w = Math.round(c.clientWidth * k), h = Math.round(c.clientHeight * k);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    return k;
  }
  /** How shut the lids are at `now`. */
  lids(now) {
    if (this.calm) return 0;
    const t = now - this.nextBlink;
    if (t > 190) { this.nextBlink = now + 2200 + Math.random() * 4200; return 0; }
    return t < 0 ? 0 : t < 70 ? t / 70 : t < 95 ? 1 : 1 - (t - 95) / 95;
  }
  look(dt, now) {
    let to = [0, 1, 0];
    if (this.looking && this.sitter?.spots) to = unit(sub(this.looking, this.sitter.spots.between));
    else if (!this.calm) to = unit([Math.sin(now / 3700) * 0.10, 1, Math.sin(now / 5300) * 0.05]);
    const yaw = Math.max(-0.42, Math.min(0.42, Math.atan2(to[0], Math.max(0.05, to[1])))), up = Math.max(-0.26, Math.min(0.26, Math.asin(to[2])));
    const aim = [Math.sin(yaw) * Math.cos(up), Math.cos(yaw) * Math.cos(up), Math.sin(up)], t = 1 - Math.exp(-dt * 12);
    this.gaze = unit(add(mul(this.gaze, 1 - t), mul(aim, t)));
  }
  render(now) {
    const dt = Math.min(0.1, (now - this.last) / 1000), gl = this.gl, k = this.fit(), c = this.canvas; this.last = now;
    gl.disable(gl.SCISSOR_TEST); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!c.width || !c.height) return;
    const glide = this.calm ? 1 : 1 - Math.exp(-dt * this.quick), swing = this.calm ? 1 : 1 - Math.exp(-dt * 9);
    for (const q of ['yaw', 'pitch', 'far']) this.eye[q] += (this.want[q] - this.eye[q]) * swing;
    const under = Math.round(this.left * k), h = c.height - under;
    if (this.nine.length) {
      const w = c.width / 3, high = h / 3;
      this.nine.forEach((s, i) => {
        if (!s.now) return;
        s.step(glide, 0);
        const near = i === this.over ? 0.72 : 0.80, cam = this.camera(s, w / high, { yaw: this.eye.yaw, pitch: this.eye.pitch, far: near }, this.aim(s, 'face'));
        this.draw(s, cam, [Math.round((i % 3) * w), Math.round(under + (2 - Math.floor(i / 3)) * high), Math.round(w), Math.round(high)]);
      });
      return;
    }
    const s = this.sitter; if (!s?.now) return;
    this.look(dt, now); s.step(glide, this.lids(now));
    // The camera glides between parts, but holds on to the face itself, so that a chin pulled down goes down.
    const a = this.aim(s), hold = this.eye.view === 'figure' ? [0, 0, 0] : s.spots.between, off = sub(a.at, hold), e = this.eye;
    if (!e.off) { e.off = off; e.back = a.back; e.hold = [...hold]; }
    e.off = e.off.map((v, i) => mix(v + (e.view === e.was ? 0 : e.hold[i] - hold[i]), off[i], swing)); e.back = mix(e.back, a.back, swing); e.hold = [...hold]; e.was = e.view;
    this.cam = this.camera(s, c.width / h, e, { at: add(hold, e.off), back: e.back });
    // He goes on down behind the buttons, though the middle of the view is above them.
    const lift = new Float32Array([1, 0, 0, 0, 0, h / c.height, 0, 0, 0, 0, 1, 0, 0, under / c.height, 0, 1]);
    this.draw(s, { ...this.cam, seen: times(lift, this.cam.seen) }, [0, 0, c.width, c.height], { floor: true });
  }
  /** A portrait on a small 2D canvas. Drawn in a corner of the stage and copied before anybody sees. */
  portrait(sitter, small, { view = 'face', far = 1, yaw = 0.42 } = {}) {
    const gl = this.gl, w = small.width, h = small.height, c = this.canvas;
    if (c.width < w || c.height < h) return false;
    sitter.gaze = [0, 1, 0]; sitter.step(1, 0);
    gl.disable(gl.SCISSOR_TEST); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const clay = this.clay; this.clay = false;
    this.draw(sitter, this.camera(sitter, w / h, { yaw, pitch: 0.04, far }, this.aim(sitter, view)), [0, c.height - h, w, h], { body: view in CLOTHES });
    this.clay = clay;
    const g = small.getContext('2d'); g.clearRect(0, 0, w, h); g.drawImage(c, 0, 0, w, h, 0, 0, w, h);
    return true;
  }
}