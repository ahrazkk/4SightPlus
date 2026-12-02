/* 4Sight v2 demo: simulation + a faithful JS port of the project's real logic.
 *
 * Ported from the Python/C sources:
 *   safety.py / safety.c      floor filter, sectors, hysteresis, Theil-Sen TTC boost, hard floor
 *   haptics_model.py / .c     motor pulse patterns and fault patterns
 *   cobs_crc.py / proto.c     COBS framing and CRC-16/CCITT-FALSE (every frame goes through it)
 *   fuse.py, hazards.py       camera + range fusion, severity with hysteresis, TTC, corridor rule
 *   arbiter.py, cues.py       P0-P3 priorities, 2 s speech spacing, never "clear"
 *   pipeline.py               fault detection with a 3 s start-up grace
 *
 * Everything in here is SIMULATED. No DOM, no three.js: Node can run it for tests.
 */
(function (root) {
  'use strict';

  const DEG = Math.PI / 180;

  // ------------------------------------------------------------------ utilities
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(rng) {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  function roundHalfAway(x) { return x >= 0 ? Math.floor(x + 0.5) : -Math.floor(-x + 0.5); }
  function interpLog(table, lux) {
    // table: [[lux, value], ...] ascending; interpolate on log10(1 + lux)
    const f = (l) => Math.log10(1 + l);
    const x = f(Math.max(0, lux));
    if (x <= f(table[0][0])) return table[0][1];
    for (let i = 1; i < table.length; i++) {
      const x0 = f(table[i - 1][0]), x1 = f(table[i][0]);
      if (x <= x1) return table[i - 1][1] + (table[i][1] - table[i - 1][1]) * (x - x0) / (x1 - x0);
    }
    return table[table.length - 1][1];
  }

  // ------------------------------------------------------------------ geometry
  const TOF_FOV = 45;
  function zoneCentresDeg(side = 8, fov = TOF_FOV) {
    const s = fov / side;
    return Array.from({ length: side }, (_, i) => -fov / 2 + s * (i + 0.5));
  }
  const CENTRES = zoneCentresDeg();
  function rayFromAngles(azDeg, elDeg) {
    const x = Math.tan(azDeg * DEG), y = Math.tan(elDeg * DEG), z = 1;
    const n = Math.hypot(x, y, z);
    return [x / n, y / n, z / n];
  }
  // Sensor frame: x right, y up, z forward. Row 0 looks up, col 0 looks left.
  const ZONE_RAYS = [];
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) ZONE_RAYS.push(rayFromAngles(CENTRES[c], -CENTRES[r]));
  function rotatePitch(v, pDeg) {
    const p = pDeg * DEG, [x, y, z] = v;
    return [x, y * Math.cos(p) + z * Math.sin(p), -y * Math.sin(p) + z * Math.cos(p)];
  }
  // sensor frame -> sim world frame (x right, y forward, z up)
  const toWorld = (v) => [v[0], v[2], v[1]];

  function clockHour(bearing) {
    const h = ((Math.round(bearing / 30) % 12) + 12) % 12;
    return h === 0 ? 12 : h;
  }
  function distanceBand(r) {
    if (r < 0.75) return 'very close';
    if (r < 1.5) return '1 metre';
    if (r < 2.5) return '2 metres';
    return '3 or more metres';
  }
  const KNOWN_HEIGHTS = { person: 1.7, chair: 0.9, car: 1.5, dog: 0.55, bench: 0.8 };

  // Camera model (the head camera): 640x480, 70 deg HFOV, co-mounted with the ToF.
  const CAM = (() => {
    const w = 640, h = 480, hfov = 70;
    const fx = (w / 2) / Math.tan(hfov / 2 * DEG);
    return { w, h, hfov, fx, fy: fx, cx: w / 2, cy: h / 2, vfov: 2 * Math.atan((h / 2) / fx) / DEG };
  })();
  const bearingOfU = (u) => Math.atan((u - CAM.cx) / CAM.fx) / DEG;
  const elevOfV = (v) => Math.atan((CAM.cy - v) / CAM.fy) / DEG;

  // ------------------------------------------------------------------ safety (port of safety.py)
  const VALID = new Set([5, 9]);
  const NO_TARGET = 255;
  const NO_OBS = 0xffff;
  const Z = { INVALID: 0, OBSTACLE: 1, GROUND: 2, OVERHEAD: 3 };
  const SAFETY_CFG = {
    warn_mm: 2300, mid_mm: 1600, near_mm: 1000, hard_floor_mm: 500, hyst_mm: 150,
    sensor_height_mm: 1600, mount_tilt_deg: 7.0, ground_tol: 0.15, overhead_clear_mm: 300,
    ttc_boost_s: 1.5, min_closing_mm_s: 200,
  };
  const HISTORY = 8, MIN_SAMPLES = 4;

  const sectorOfCol = (c) => (c <= 2 ? 0 : c <= 4 ? 1 : 2);

  function classify(dist, status, headPitch, cfg) {
    const bore = headPitch - cfg.mount_tilt_deg;
    const out = new Array(64);
    for (let i = 0; i < 64; i++) {
      if (!VALID.has(status[i])) { out[i] = Z.INVALID; continue; }
      const d = dist[i];
      const vy = rotatePitch(ZONE_RAYS[i], bore)[1];
      if (vy < -0.03) {
        const dg = cfg.sensor_height_mm / -vy;
        if (d >= dg * (1 - cfg.ground_tol)) { out[i] = Z.GROUND; continue; }
      }
      if (d * vy > cfg.overhead_clear_mm) { out[i] = Z.OVERHEAD; continue; }
      out[i] = Z.OBSTACLE;
    }
    return out;
  }
  function sectorMinima(dist, classes) {
    const m = [NO_OBS, NO_OBS, NO_OBS];
    for (let i = 0; i < 64; i++) {
      if (classes[i] !== Z.OBSTACLE) continue;
      const s = sectorOfCol(i % 8);
      if (dist[i] < m[s]) m[s] = dist[i];
    }
    return m;
  }
  function levelOf(d, cfg) {
    if (d < cfg.near_mm) return 3;
    if (d < cfg.mid_mm) return 2;
    if (d < cfg.warn_mm) return 1;
    return 0;
  }
  function levelHyst(d, prev, cfg) {
    const raw = levelOf(d, cfg);
    if (raw >= prev) return raw;
    return Math.max(raw, Math.min(prev, levelOf(d - cfg.hyst_mm, cfg)));
  }
  function closingSpeed(tms, dmm) {
    const n = tms.length;
    if (n < MIN_SAMPLES) return 0;
    const s = [];
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        const dt = tms[j] - tms[i];
        if (dt > 0) s.push(-(dmm[j] - dmm[i]) * 1000 / dt);
      }
    if (!s.length) return 0;
    s.sort((a, b) => a - b);
    const k = s.length;
    const mid = k % 2 ? s[(k - 1) / 2] : (s[k / 2 - 1] + s[k / 2]) / 2;
    return roundHalfAway(mid);
  }
  function newSafetyState() { return { sectors: [0, 1, 2].map(() => ({ level: 0, ms: [], mm: [] })) }; }
  function updateSectors(st, tms, mins, cfg) {
    const threat = [0, 0, 0], closing = [0, 0, 0];
    for (let s = 0; s < 3; s++) {
      const ss = st.sectors[s], d = mins[s];
      if (d === NO_OBS) { ss.level = 0; ss.ms.length = 0; ss.mm.length = 0; continue; }
      ss.ms.push(tms); ss.mm.push(d);
      if (ss.ms.length > HISTORY) { ss.ms.shift(); ss.mm.shift(); }
      ss.level = levelHyst(d, ss.level, cfg);
      let level = ss.level;
      const v = closingSpeed(ss.ms, ss.mm);
      closing[s] = v;
      if (v >= cfg.min_closing_mm_s && d < cfg.ttc_boost_s * v) level = Math.min(3, level + 1);
      if (s === 1 && d < cfg.hard_floor_mm) level = 3; // S2: the host cannot suppress this
      threat[s] = level;
    }
    return { threat, closing };
  }
  function safetyUpdate(st, tms, dist, status, pitch, cfg) {
    const classes = classify(dist, status, pitch, cfg);
    const min_mm = sectorMinima(dist, classes);
    const { threat, closing } = updateSectors(st, tms, min_mm, cfg);
    return { threat, min_mm, closing, classes };
  }

  // ------------------------------------------------------------------ haptics (port)
  const PAT = { OFF: 0, SLOW: 1, FAST: 2, CONT: 3, TAP: 4, HOST_LOST: 0x20, SENSOR: 0x21 };
  const LEVEL_PAT = [PAT.OFF, PAT.SLOW, PAT.FAST, PAT.CONT];
  function patternOn(p, e) {
    if (p === PAT.OFF || e < 0) return false;
    if (p === PAT.CONT) return true;
    if (p === PAT.SLOW) return e % 600 < 80;
    if (p === PAT.FAST) return e % 250 < 80;
    if (p === PAT.TAP) return e % 1e6 < 60;
    if (p === PAT.HOST_LOST) { const ph = e % 30000; return ph < 1500 && ph % 500 < 300; }
    if (p === PAT.SENSOR) { const ph = e % 5000; return ph < 1000 && ph % 500 < 300; }
    return false;
  }
  class Haptics {
    constructor() { this.level = [0, 0]; this.cmd = [{ p: 0, s: 0, u: 0 }, { p: 0, s: 0, u: 0 }]; this.fault = 0; this.faultStart = 0; }
    setThreat(t) { this.level = [Math.max(t[0], t[1]), Math.max(t[2], t[1])]; }
    command(mask, p, dur, now) { for (let m = 0; m < 2; m++) if (mask & (1 << m)) this.cmd[m] = { p, s: now, u: now + dur }; }
    setFault(p, now) { if (p !== this.fault) { this.fault = p; this.faultStart = now; } }
    output(now) {
      const out = [false, false];
      for (let m = 0; m < 2; m++) {
        const base = LEVEL_PAT[this.level[m]];
        let on = patternOn(base, now);
        const c = this.cmd[m];
        if (now < c.u) on = on || patternOn(c.p, now - c.s);
        if (base === PAT.OFF && now >= c.u) on = on || patternOn(this.fault, now - this.faultStart);
        out[m] = on;
      }
      return out;
    }
  }

  // ------------------------------------------------------------------ protocol (port of cobs_crc.py / protocol.py)
  function crc16(bytes) {
    let crc = 0xffff;
    for (const b of bytes) {
      crc ^= b << 8;
      for (let i = 0; i < 8; i++) crc = crc & 0x8000 ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
    }
    return crc;
  }
  function cobsEncode(data) {
    const out = [0];
    let codeIdx = 0, code = 1;
    const last = data.length - 1;
    for (let i = 0; i < data.length; i++) {
      const b = data[i];
      if (b !== 0) { out.push(b); code++; }
      if (b === 0 || code === 0xff) {
        out[codeIdx] = code; code = 1; codeIdx = out.length;
        if (b === 0 || i < last) out.push(0);
      }
    }
    if (codeIdx < out.length) out[codeIdx] = code;
    return out;
  }
  function cobsDecode(data) {
    const out = [];
    let i = 0;
    const n = data.length;
    while (i < n) {
      const code = data[i];
      if (code === 0 || i + code > n) return null;
      for (let k = 1; k < code; k++) { if (data[i + k] === 0) return null; out.push(data[i + k]); }
      i += code;
      if (code !== 0xff && i < n) out.push(0);
    }
    return out;
  }
  const MSG = { RANGE: 0x01, IMU: 0x02, BUTTON: 0x04, HEARTBEAT: 0x05, SAFETY: 0x06, HAPTIC_CMD: 0x10, HOST_HB: 0x11, CONFIG: 0x12 };
  const u16 = (v) => [v & 0xff, (v >>> 8) & 0xff];
  const u32 = (v) => [v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff];
  function frameRaw(type, seq, payload) {
    const body = [type, seq & 0xff, ...payload];
    return [...body, ...u16(crc16(body))];
  }
  function encodeFrame(type, seq, payload) { return [...cobsEncode(frameRaw(type, seq, payload)), 0]; }
  function payloadOf(msg) {
    switch (msg.type) {
      case MSG.RANGE: { const p = [...u32(msg.t_us), msg.sensor, msg.res]; for (const d of msg.dist) p.push(...u16(d)); p.push(...msg.status); return p; }
      case MSG.SAFETY: return [...u32(msg.t_us), ...msg.threat, ...u16(msg.min_mm[0]), ...u16(msg.min_mm[1]), ...u16(msg.min_mm[2])];
      case MSG.HEARTBEAT: return [...u32(msg.uptime_ms), msg.mode, ...u16(msg.faults)];
      case MSG.IMU: return [...u32(msg.t_us), ...msg.q.flatMap((c) => u16(c & 0xffff))];
      case MSG.BUTTON: return [...u32(msg.t_us), msg.button, msg.event];
      case MSG.HOST_HB: return u32(msg.host_ms);
      case MSG.HAPTIC_CMD: return [msg.mask, msg.pattern, msg.intensity, ...u16(msg.duration_ms)];
      default: return [];
    }
  }
  const rd16 = (b, i) => b[i] | (b[i + 1] << 8);
  const rd32 = (b, i) => (b[i] | (b[i + 1] << 8) | (b[i + 2] << 16) | (b[i + 3] << 24)) >>> 0;
  function decodeFrame(enc) {
    const raw = cobsDecode(enc);
    if (!raw || raw.length < 4) return null;
    const body = raw.slice(0, -2);
    if (crc16(body) !== rd16(raw, raw.length - 2)) return null;
    const type = body[0], seq = body[1], p = body.slice(2);
    switch (type) {
      case MSG.RANGE: { const res = p[5]; const dist = [], status = p.slice(6 + 2 * res); for (let i = 0; i < res; i++) dist.push(rd16(p, 6 + 2 * i)); return { type, seq, t_us: rd32(p, 0), res, dist, status }; }
      case MSG.SAFETY: return { type, seq, t_us: rd32(p, 0), threat: [p[4], p[5], p[6]], min_mm: [rd16(p, 7), rd16(p, 9), rd16(p, 11)] };
      case MSG.HEARTBEAT: return { type, seq, uptime_ms: rd32(p, 0), mode: p[4], faults: rd16(p, 5) };
      case MSG.IMU: { const q = [0, 1, 2, 3].map((k) => { const v = rd16(p, 4 + 2 * k); return v > 32767 ? v - 65536 : v; }); return { type, seq, t_us: rd32(p, 0), q }; }
      case MSG.BUTTON: return { type, seq, t_us: rd32(p, 0), button: p[4], event: p[5] };
      case MSG.HOST_HB: return { type, seq, host_ms: rd32(p, 0) };
      case MSG.HAPTIC_CMD: return { type, seq, mask: p[0], pattern: p[1], intensity: p[2], duration_ms: rd16(p, 3) };
      default: return null;
    }
  }
  class Splitter {
    constructor() { this.buf = []; }
    feed(bytes) { const out = []; for (const b of bytes) { if (b === 0) { if (this.buf.length) out.push(this.buf); this.buf = []; } else this.buf.push(b); } return out; }
  }
  function pitchToQuat(pitchDeg) { const p = pitchDeg * DEG / 2; return [Math.round(Math.cos(p) * 16384), Math.round(Math.sin(p) * 16384), 0, 0]; }
  function quatToPitch(q) { const [w, x, y, z] = q.map((c) => c / 16384); return Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)) / DEG; }

  // ------------------------------------------------------------------ world
  // Sim frame: x right, y forward, z up (metres). Obstacles are axis-aligned boxes.
  // Material flags: glass = optical sensors see through it; angled = sound glances off it.
  function box(id, name, cls, lo, hi, extra) { return Object.assign({ id, name, cls, lo, hi, glass: false, angled: false, vel: [0, 0], kind: id }, extra || {}); }
  const CORRIDOR_END = 13.2;
  const LINE = { route: 0.45, empty: 0.45, branch: 0, person: 0 }; // walking line: keep right indoors
  function buildWorld(scenario) {
    const obs = [];
    const walls = [];
    if (scenario === 'route' || scenario === 'empty') {
      walls.push(box('wallL', 'wall', null, [-1.4, -3, 0], [-1.25, CORRIDOR_END, 2.7], { kind: 'wall' }));
      walls.push(box('wallR', 'wall', null, [1.25, -3, 0], [1.4, CORRIDOR_END, 2.7], { kind: 'wall' }));
    }
    if (scenario === 'route') {
      // Indoors: chair beside the path, a cabinet door left open at head height, a glass door.
      obs.push(box('chair', 'chair', 'chair', [-1.1, 4.0, 0], [-0.6, 4.5, 0.9], { beside: true }));
      obs.push(box('cabinetBody', 'wall cabinet', null, [0.85, 7.95, 1.3], [1.25, 8.6, 1.92], { kind: 'cabinetBody' }));
      obs.push(box('cabinet', 'open cabinet door', null, [0.575, 7.474, 1.32], [0.85, 7.95, 1.9], { angled: true, hinge: [0.85, 7.95], doorLen: 0.55, doorAngle: 60 }));
      obs.push(box('glass', 'glass door', null, [-1.25, 13.0, 0], [0.6, 13.04, 2.2], { glass: true }));
      // Outdoors: an overhanging branch, a sign pole on the walking line, a person walking toward you.
      obs.push(box('branch', 'overhanging branch', null, [-0.3, 17.2, 1.5], [0.9, 17.5, 1.85]));
      obs.push(box('pole', 'sign pole', null, [0.39, 24.0, 0], [0.51, 24.12, 2.45], { thin: true }));
      obs.push(box('person', 'person', 'person', [-0.05, 33, 0], [0.45, 33.3, 1.75], { kind: 'person', spawnAt: 27, baseX: 0.2 }));
    } else if (scenario === 'branch') {
      obs.push(box('branch', 'overhanging branch', null, [-0.4, 6.0, 1.45], [0.5, 6.3, 1.85]));
    } else if (scenario === 'person') {
      obs.push(box('person', 'person', 'person', [-0.55, 9, 0], [-0.05, 9.3, 1.75], { kind: 'person', baseX: -0.3, active: true }));
    }
    const length = scenario === 'route' ? 36 : scenario === 'empty' ? 14 : 10;
    return { scenario, obstacles: obs, walls, length };
  }

  // Slab test: entry distance along unit ray d, or Infinity.
  function rayBox(o, d, lo, hi) {
    let tn = -Infinity, tf = Infinity;
    for (let i = 0; i < 3; i++) {
      if (Math.abs(d[i]) < 1e-12) { if (o[i] < lo[i] || o[i] > hi[i]) return Infinity; continue; }
      let t1 = (lo[i] - o[i]) / d[i], t2 = (hi[i] - o[i]) / d[i];
      if (t1 > t2) { const t = t1; t1 = t2; t2 = t; }
      if (t1 > tn) tn = t1;
      if (t2 < tf) tf = t2;
      if (tn > tf) return Infinity;
    }
    if (tf < 0) return Infinity;
    return tn > 0 ? tn : Infinity;
  }
  // opts.optical: glass is transparent. opts.sound: angled surfaces deflect the echo.
  function raycast(world, o, d, opts) {
    let best = Infinity, what = null;
    if (d[2] < -1e-6) { const t = -o[2] / d[2]; if (t > 0) { best = t; what = 'floor'; } }
    const all = world.walls.concat(world.obstacles);
    for (const b of all) {
      if (b.hidden) continue;
      if (opts.optical && b.glass) continue;
      if (opts.sound && b.angled) continue;
      const t = rayBox(o, d, b.lo, b.hi);
      if (t < best) { best = t; what = b.id; }
    }
    return { t: best, what };
  }

  // ------------------------------------------------------------------ sensors
  // Range tables: [ambient sunlight lux, max range m] per target.
  // ToF 8x8 @ 15 Hz, inner zones [datasheet DS13754 / DS14161]: dark and 5 klux. 5 klux is
  // about overcast daylight; direct sun (~100 klux) has no published figure, so the 100 klux
  // points are EXTRAPOLATIONS. LiDAR: TFmini-S rated to 70 klux (12 m, 7 m on 10 % targets).
  // Ultrasonic is sunlight-immune. Indoors there is (almost) no 940 nm sunlight: lux = 0.
  const SENSORS = {
    l5cx: { key: 'l5cx', label: 'Multizone ToF · VL53L5CX', short: 'ToF VL53L5CX', kind: 'grid', hz: 15, optical: true,
      range: { white: [[0, 3.5], [5000, 1.1], [100000, 0.3]], grey: [[0, 1.3], [5000, 0.8], [100000, 0.2]] } },
    l8cx: { key: 'l8cx', label: 'Multizone ToF · VL53L8CX', short: 'ToF VL53L8CX', kind: 'grid', hz: 15, optical: true,
      range: { white: [[0, 4.0], [5000, 1.55], [100000, 0.6]], grey: [[0, 2.45], [5000, 1.15], [100000, 0.4]] } },
    mb1240: { key: 'mb1240', label: 'Ultrasonic · MaxBotix MB1240', short: 'Ultrasonic MB1240', kind: 'cone', hz: 10, optical: false, cone: 10,
      range: { white: [[0, 7.65], [100000, 7.65]], grey: [[0, 7.65], [100000, 7.65]] } },
    hcsr04: { key: 'hcsr04', label: 'Ultrasonic · HC-SR04 class', short: 'Ultrasonic HC-SR04', kind: 'cone', hz: 8, optical: false, cone: 15,
      range: { white: [[0, 4.0], [100000, 4.0]], grey: [[0, 4.0], [100000, 4.0]] } },
    tfmini: { key: 'tfmini', label: 'Single-point LiDAR · TFmini-S', short: 'LiDAR TFmini-S', kind: 'beam', hz: 15, optical: true, beam: 2,
      range: { white: [[0, 12], [70000, 12], [100000, 10]], grey: [[0, 7], [70000, 7], [100000, 6]] } },
    camera: { key: 'camera', label: 'Camera only (no range sensor)', short: 'Camera only', kind: 'none', hz: 15, optical: true,
      range: { white: [[0, 0]], grey: [[0, 0]] } },
    fusion: { key: 'fusion', label: 'Fusion · VL53L8CX + TFmini-S + MB1240', short: 'Recommended fusion', kind: 'fusion', hz: 15, optical: true,
      parts: ['l8cx', 'tfmini', 'mb1240'] },
  };
  const maxRange = (sensor, lux, target) => interpLog(sensor.range[target || 'white'], lux);

  // One multizone frame: 3x3 sub-rays per zone, the zone reports the nearest distance
  // that at least 2 of 9 sub-rays agree on (a thin pole only fills part of a zone).
  const SUB = [-1.875, 0, 1.875];
  const FORWARD_TILT = 0; // single-point sensors look level: a forward long look at head height
  function renderGrid(world, origin, headPitch, tiltDeg, rangeM, rng, noisy) {
    const bore = headPitch - tiltDeg;
    const dist = new Array(64), status = new Array(64), hits = new Array(64);
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const ts = [];
        let centreHit = null;
        for (const dr of SUB) for (const dc of SUB) {
          const v = toWorld(rotatePitch(rayFromAngles(CENTRES[c] + dc, -CENTRES[r] - dr), bore));
          const h = raycast(world, origin, v, { optical: true });
          if (dr === 0 && dc === 0) centreHit = h;
          if (h.t <= rangeM) ts.push(h);
        }
        const i = r * 8 + c;
        ts.sort((a, b) => a.t - b.t);
        let pick = null;
        for (let k = 0; k < ts.length; k++) {
          let n = 0;
          for (let j = k; j < ts.length && ts[j].t <= ts[k].t * 1.06; j++) n++;
          if (n >= 2) { pick = ts[k]; break; }
        }
        if (!pick && ts.length >= 5) pick = ts[Math.floor(ts.length / 2)];
        if (!pick) { dist[i] = 0; status[i] = NO_TARGET; hits[i] = { t: Math.min(centreHit.t, rangeM), what: null }; continue; }
        let mm = pick.t * 1000;
        if (noisy) {
          mm += gauss(rng) * (8 + 0.015 * mm);
          if (rng() < 0.01) { dist[i] = Math.max(0, Math.round(mm)); status[i] = 12; hits[i] = pick; continue; }
        }
        dist[i] = clamp(Math.round(mm), 0, 65534);
        status[i] = 5;
        hits[i] = pick;
      }
    }
    return { dist, status, hits };
  }
  // Cone (ultrasonic) or beam (LiDAR): one distance, nearest echo inside the cone.
  function renderSingle(world, origin, headPitch, tiltDeg, sensor, rangeM, rng, noisy) {
    const half = (sensor.kind === 'cone' ? sensor.cone : sensor.beam) / 2;
    const steps = sensor.kind === 'cone' ? [-1, -0.5, 0, 0.5, 1] : [-1, 0, 1];
    const bore = headPitch - tiltDeg;
    let best = Infinity, what = null;
    for (const a of steps) for (const b of steps) {
      if (a * a + b * b > 1.01) continue;
      const v = toWorld(rotatePitch(rayFromAngles(a * half, b * half), bore));
      const h = raycast(world, origin, v, { optical: sensor.optical, sound: !sensor.optical });
      if (h.what === 'floor') continue; // floor is far outside these narrow cones
      if (h.t < best) { best = h.t; what = h.what; }
    }
    if (best > rangeM) return { d: NO_OBS, what: null, t: rangeM };
    let mm = best * 1000;
    if (noisy) mm += gauss(rng) * (sensor.kind === 'cone' ? 10 + 0.01 * mm : 5 + 0.01 * mm);
    return { d: clamp(Math.round(mm), 0, 65534), what, t: best };
  }

  // ------------------------------------------------------------------ virtual MCU
  const MODE = { NORMAL: 0, STANDALONE: 1 };
  const FAULT = { TOF_STALE: 1, HOST_LOST: 8 };
  class VirtualMcu {
    constructor(sensor, seed) {
      this.sensor = sensor;
      this.cfg = Object.assign({}, SAFETY_CFG);
      this.state = newSafetyState();
      this.haptics = new Haptics();
      this.rng = mulberry32(seed || 1);
      this.mode = MODE.STANDALONE;
      this.faults = 0;
      this.seq = 0;
      this.nextTof = 0; this.nextImu = 0; this.nextHb = 0;
      this.lastTof = 0;
      this.hostHb = null;
      this.tofFault = false;
      this.last = null; // last safety output + render, for the UI
      this.rx = new Splitter();
      this.pendingButtons = [];
      this.lastFrames = {};
    }
    emit(type, msg) {
      const bytes = encodeFrame(type, this.seq, payloadOf(Object.assign({ type }, msg)));
      this.lastFrames[type] = { seq: this.seq, raw: frameRaw(type, this.seq, payloadOf(Object.assign({ type }, msg))), enc: bytes };
      this.seq = (this.seq + 1) & 0xff;
      return bytes;
    }
    receive(bytes, nowMs) {
      for (const f of this.rx.feed(bytes)) {
        const m = decodeFrame(f);
        if (!m) continue;
        if (m.type === MSG.HOST_HB) this.hostHb = nowMs;
        else if (m.type === MSG.HAPTIC_CMD) this.haptics.command(m.mask, m.pattern, m.duration_ms, nowMs);
      }
    }
    press(button, event) { this.pendingButtons.push({ button, event }); }
    step(nowMs, env) {
      let out = [];
      const tUs = (nowMs * 1000) >>> 0;
      for (const b of this.pendingButtons) out = out.concat(this.emit(MSG.BUTTON, { t_us: tUs, button: b.button, event: b.event }));
      this.pendingButtons = [];
      const sensor = this.sensor;
      const period = 1000 / sensor.hz;
      if (nowMs >= this.nextTof && sensor.kind !== 'none') {
        this.nextTof = nowMs + period;
        if (!this.tofFault) {
          let res;
          if (sensor.kind === 'grid' || sensor.kind === 'fusion') {
            const gs = sensor.kind === 'grid' ? sensor : SENSORS.l8cx;
            const rangeM = maxRange(gs, env.lux, env.target);
            const g = renderGrid(env.world, env.origin, env.pitch, this.cfg.mount_tilt_deg, rangeM, this.rng, env.noisy);
            const classes = classify(g.dist, g.status, env.pitch, this.cfg);
            const mins = sectorMinima(g.dist, classes);
            const extra = {};
            if (sensor.kind === 'fusion') {
              // Sensor diversity: forward LiDAR and ultrasonic feed the centre sector.
              const li = renderSingle(env.world, env.origin, env.pitch, FORWARD_TILT, SENSORS.tfmini, maxRange(SENSORS.tfmini, env.lux, env.target), this.rng, env.noisy);
              if (nowMs >= (this.nextUltra || 0)) {
                this.nextUltra = nowMs + 100;
                this.ultra = renderSingle(env.world, env.origin, env.pitch, FORWARD_TILT, SENSORS.mb1240, maxRange(SENSORS.mb1240, env.lux, env.target), this.rng, env.noisy);
              }
              extra.lidar = li; extra.ultra = this.ultra;
              const fwd = [li.d, this.ultra ? this.ultra.d : NO_OBS];
              for (const d of fwd) if (d !== NO_OBS && d < this.cfg.warn_mm + 400 && d < mins[1]) mins[1] = d;
            }
            const u = updateSectors(this.state, nowMs, mins, this.cfg);
            res = Object.assign({ threat: u.threat, closing: u.closing, min_mm: mins, classes, grid: g, rangeM }, extra);
            out = out.concat(this.emit(MSG.RANGE, { t_us: tUs, sensor: 0, res: 64, dist: g.dist, status: g.status }));
          } else {
            const rangeM = maxRange(sensor, env.lux, env.target);
            const s = renderSingle(env.world, env.origin, env.pitch, FORWARD_TILT, sensor, rangeM, this.rng, env.noisy);
            const mins = [NO_OBS, s.d, NO_OBS];
            const u = updateSectors(this.state, nowMs, mins, this.cfg);
            res = { threat: u.threat, closing: u.closing, min_mm: mins, single: s, rangeM };
          }
          res.t = nowMs;
          this.last = res;
          this.lastTof = nowMs;
          this.haptics.setThreat(res.threat);
          if (env.onThreat && Math.max(...res.threat) >= 1) env.onThreat(res);
          out = out.concat(this.emit(MSG.SAFETY, { t_us: tUs, threat: res.threat, min_mm: res.min_mm }));
        }
      }
      if (nowMs >= this.nextImu) {
        this.nextImu = nowMs + 33;
        out = out.concat(this.emit(MSG.IMU, { t_us: tUs, q: pitchToQuat(env.pitch) }));
      }
      const tofStale = sensor.kind !== 'none' && nowMs - this.lastTof > 200;
      const hostLost = this.hostHb === null || nowMs - this.hostHb > 500;
      this.faults = (tofStale ? FAULT.TOF_STALE : 0) | (hostLost ? FAULT.HOST_LOST : 0);
      this.mode = hostLost ? MODE.STANDALONE : MODE.NORMAL;
      if (tofStale) {
        this.haptics.setThreat([0, 0, 0]); // unknown, not "clear": the fault pattern says so
        this.haptics.setFault(PAT.SENSOR, nowMs);
      } else if (hostLost) this.haptics.setFault(PAT.HOST_LOST, nowMs);
      else this.haptics.setFault(PAT.OFF, nowMs);
      if (nowMs >= this.nextHb) {
        this.nextHb = nowMs + 100;
        out = out.concat(this.emit(MSG.HEARTBEAT, { uptime_ms: nowMs >>> 0, mode: this.mode, faults: this.faults }));
      }
      this.motors = this.haptics.output(nowMs);
      return out;
    }
  }

  // ------------------------------------------------------------------ host: tracker, enrich, fusion, hazards
  function iou(a, b) {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy;
    if (inter <= 0) return 0;
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
  }
  class IouTracker {
    constructor() { this.tracks = []; this.next = 1; }
    update(dets, t) {
      this.tracks = this.tracks.filter((tr) => tr.missed < 15 && t - tr.seen <= 5);
      const pairs = [];
      this.tracks.forEach((tr, ti) => dets.forEach((d, di) => { if (tr.cls === d.cls) pairs.push([iou(tr.box, d.box), ti, di]); }));
      pairs.sort((a, b) => b[0] - a[0]);
      const usedT = new Set(), assigned = new Map();
      for (const [s, ti, di] of pairs) { if (s < 0.3) break; if (usedT.has(ti) || assigned.has(di)) continue; usedT.add(ti); assigned.set(di, ti); }
      this.tracks.forEach((tr, ti) => { if (!usedT.has(ti)) tr.missed++; });
      return dets.map((d, di) => {
        let tr;
        if (assigned.has(di)) { tr = this.tracks[assigned.get(di)]; tr.box = d.box; tr.hits++; tr.seen = t; tr.missed = 0; }
        else { tr = { id: this.next++, cls: d.cls, box: d.box, hits: 1, seen: t, missed: 0 }; this.tracks.push(tr); }
        return Object.assign({}, d, { track: tr.hits >= 2 ? tr.id : null });
      });
    }
  }
  function enrich(d, tCapture) {
    const [x1, y1, x2, y2] = d.box;
    const clipped = y1 <= 3 || y2 >= CAM.h - 3;
    const h = KNOWN_HEIGHTS[d.cls];
    return Object.assign({}, d, {
      t: tCapture,
      bearing: bearingOfU((x1 + x2) / 2), bl: bearingOfU(x1), br: bearingOfU(x2),
      et: elevOfV(y1), eb: elevOfV(y2),
      mono: !clipped && h && y2 - y1 >= 4 ? CAM.fy * h / (y2 - y1) : null,
    });
  }
  function percentile(vals, pct) {
    const s = vals.slice().sort((a, b) => a - b);
    if (s.length === 1) return s[0];
    const k = (s.length - 1) * pct / 100, lo = Math.floor(k), hi = Math.ceil(k);
    return s[lo] + (s[hi] - s[lo]) * (k - lo);
  }
  function colsFor(l, r) { const out = []; const st = TOF_FOV / 8; for (let c = 0; c < 8; c++) { const lo = -TOF_FOV / 2 + st * c, hi = lo + st; if (hi > l && lo < r) out.push(c); } return out; }
  function rowsFor(top, bot) { const out = []; const st = TOF_FOV / 8; for (let r = 0; r < 8; r++) { const hi = TOF_FOV / 2 - st * r, lo = hi - st; if (hi > bot && lo < top) out.push(r); } return out; }
  const SECTOR_NAMES = ['LEFT', 'CENTRE', 'RIGHT'];
  function fuse(dets, range, t) {
    const obs = [];
    for (const d of dets) {
      let rng = null, src = null, tm = d.t;
      if (range && range.kind === 'grid') {
        const cols = colsFor(d.bl, d.br), rows = rowsFor(d.et, d.eb);
        const vals = [];
        for (const r of rows) for (const c of cols) { const i = r * 8 + c; if (range.classes[i] === Z.OBSTACLE) vals.push(range.dist_m[i]); }
        if (vals.length) { rng = percentile(vals, 30); src = 'fused'; tm = range.t; }
      } else if (range && range.kind === 'single' && range.d_m !== null) {
        const half = range.half;
        if (d.br > -half && d.bl < half && (d.mono === null || Math.abs(d.mono - range.d_m) < 0.8)) { rng = range.d_m; src = 'fused'; tm = range.t; }
      }
      if (rng === null && d.mono !== null) { rng = d.mono; src = 'mono'; }
      obs.push({ key: d.track !== null ? 'track:' + d.track : 'det:' + d.cls + ':' + Math.round(d.box[0]), t: tm, bearing: d.bearing, range: rng, src, cls: d.cls, track: d.track });
    }
    if (range && range.kind === 'grid') {
      const best = [null, null, null];
      for (let i = 0; i < 64; i++) {
        if (range.classes[i] !== Z.OBSTACLE) continue;
        const col = i % 8, s = sectorOfCol(col), dd = range.dist_m[i];
        if (!best[s] || dd < best[s][0]) best[s] = [dd, col];
      }
      best.forEach((e, s) => {
        if (!e || e[0] > 2.6) return;
        const bearing = CENTRES[e[1]];
        const explained = obs.some((o) => o.range !== null && o.src === 'fused' && Math.abs(o.range - e[0]) <= 0.4 && Math.abs(o.bearing - bearing) <= 15);
        if (!explained) obs.push({ key: 'sector:' + SECTOR_NAMES[s], t: range.t, bearing, range: e[0], src: 'tof', cls: null, track: null });
      });
    } else if (range && range.kind === 'single' && range.d_m !== null && range.d_m <= 2.6) {
      const explained = obs.some((o) => o.src === 'fused' && Math.abs(o.range - range.d_m) <= 0.4);
      if (!explained) obs.push({ key: 'sector:CENTRE', t: range.t, bearing: 0, range: range.d_m, src: range.src, cls: null, track: null });
    }
    return obs;
  }
  const CLASS_WEIGHT = { car: 3, bus: 3, truck: 3, motorcycle: 3, bicycle: 2.5, person: 2, dog: 2 };
  function lsClosing(hist, t, win) {
    const pts = hist.filter((p) => t - p[0] <= win);
    if (pts.length < 3) return null;
    const n = pts.length, mt = pts.reduce((a, p) => a + p[0], 0) / n, mr = pts.reduce((a, p) => a + p[1], 0) / n;
    const v = pts.reduce((a, p) => a + (p[0] - mt) ** 2, 0);
    if (v < 1e-6) return null;
    return -pts.reduce((a, p) => a + (p[0] - mt) * (p[1] - mr), 0) / v;
  }
  function rawSev(r, ttc) { if (r < 0.8 || (ttc !== null && ttc < 1.0)) return 3; if (r < 1.5) return 2; if (r < 2.3) return 1; return 0; }
  class HazardTracker {
    constructor() { this.st = new Map(); }
    update(obs, t) {
      const out = [];
      for (const o of obs) {
        let s = this.st.get(o.key);
        if (!s) { s = { sev: 0, hist: [], seen: t }; this.st.set(o.key, s); }
        s.seen = t;
        let ttc = null, sev = 0;
        if (o.range !== null) {
          if (!s.hist.length || o.t > s.hist[s.hist.length - 1][0]) { s.hist.push([o.t, o.range]); if (s.hist.length > 32) s.hist.shift(); }
          const v = lsClosing(s.hist, t, 0.8);
          if (v !== null && v >= 0.25) ttc = o.range / v;
          const raw = rawSev(o.range, ttc);
          sev = raw >= s.sev ? raw : Math.max(raw, Math.min(s.sev, rawSev(o.range - 0.3, null)));
          s.sev = sev;
          if (Math.abs(o.range * Math.sin(o.bearing * DEG)) > 0.6) sev = Math.max(0, sev - 1);
        }
        const w = o.cls === null ? 1.5 : CLASS_WEIGHT[o.cls] || 1;
        const near = o.range !== null ? 1 / (1 + o.range) : 0.15;
        const imp = w * near * Math.max(0.2, Math.cos(o.bearing * DEG)) + 0.5 * sev;
        out.push(Object.assign({}, o, { ttc, sev, imp }));
      }
      for (const [k, s] of this.st) if (t - s.seen > 1) this.st.delete(k);
      return out;
    }
  }

  // ------------------------------------------------------------------ arbiter (port of arbiter.py)
  const BANNED = ['clear', 'safe', 'nothing', 'all good', 'no obstacle', 'free'];
  function assertNoReassurance(text) {
    const l = text.toLowerCase();
    for (const w of BANNED) if (new RegExp('\\b' + w + '\\b').test(l)) throw new Error('S4 violation: ' + text);
  }
  function hazardPhrase(h) {
    const parts = [h.cls || 'obstacle', clockHour(h.bearing) + " o'clock"];
    if (h.range !== null) parts.push(distanceBand(h.range));
    const text = parts.join(', ');
    assertNoReassurance(text);
    return text;
  }
  const speechSeconds = (text) => 0.2 + text.replace(/,/g, ' ').split(/\s+/).filter(Boolean).length * 60 / 165;
  const PROACTIVE = new Set(['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck', 'dog']);
  const VEHICLES = new Set(['car', 'bus', 'truck', 'motorcycle', 'bicycle']);
  const FAULT_TEXT = { range_fault: 'range sensor fault', link_lost: 'sensor fault', camera_fault: 'camera fault', mcu_restart: 'sensor restart' };
  const earconName = (cls) => (VEHICLES.has(cls) ? 'vehicle' : cls === 'person' || cls === 'dog' ? 'person' : 'obstacle');
  const panFor = (b) => clamp(b / 45, -1, 1);
  const hapticMask = (b) => (b < -10 ? 1 : b > 10 ? 2 : 3);
  class Arbiter {
    constructor() {
      this.lastSpeech = -Infinity; this.busyUntil = -Infinity; this.mutedUntil = -Infinity;
      this.request = null; this.announced = new Map(); this.nextEarcon = -Infinity;
      this.lastHaptic = new Map(); this.active = new Set(); this.faultQ = [];
    }
    speechFree(t) { return t >= this.busyUntil && t - this.lastSpeech >= 2.0; }
    speech(t, pr, text, reason, pan) {
      assertNoReassurance(text);
      const dur = speechSeconds(text);
      this.lastSpeech = t; this.busyUntil = t + dur;
      return { pr, kind: 'speech', t, text, reason, pan: pan || 0, dur };
    }
    step(t, hazards, buttons, faults) {
      const cues = [];
      for (const b of buttons) {
        if (b === 'B') {
          if (t < this.mutedUntil) { this.mutedUntil = -Infinity; cues.push({ pr: 3, kind: 'earcon', t, text: 'unmute', reason: 'button B' }); }
          else { this.mutedUntil = t + 60; cues.push({ pr: 3, kind: 'earcon', t, text: 'mute', reason: 'button B' }); }
        } else if (b === 'A') this.request = t;
        else if (b === 'A_LONG') this.faultQ.push('description_unavailable');
      }
      for (const f of [...faults].sort()) if (!this.active.has(f)) this.faultQ.push(f);
      this.active = new Set(faults);

      const imminent = hazards.filter((h) => h.range !== null && ((Math.abs(h.bearing) <= 15 && h.range < 0.5) || (h.ttc !== null && h.ttc < 1.0 && h.sev >= 2)));
      if (imminent.length) {
        if (t < this.busyUntil) { this.busyUntil = t; cues.push({ pr: 0, kind: 'stop_speech', t, text: '', reason: 'imminent hazard' }); }
        for (const h of imminent) {
          if (h.src === 'tof' || h.src === 'ultra' || h.src === 'lidar') continue; // the MCU owns these
          if (t - (this.lastHaptic.get(h.key) ?? -Infinity) >= 0.3) {
            this.lastHaptic.set(h.key, t);
            cues.push({ pr: 0, kind: 'haptic', t, text: 'imminent ' + (h.cls || 'obstacle'), mask: hapticMask(h.bearing), reason: h.key + ' ttc ' + (h.ttc === null ? '-' : h.ttc.toFixed(2)) + ' s' });
          }
        }
      }
      const appr = hazards.filter((h) => h.sev >= 2);
      if (appr.length && t >= this.nextEarcon) {
        const h = appr.reduce((a, b) => (b.sev > a.sev || (b.sev === a.sev && b.imp > a.imp) ? b : a));
        const r = h.range !== null ? h.range : 2;
        this.nextEarcon = t + Math.min(1.5, Math.max(0.3, 0.25 + 0.45 * r));
        cues.push({ pr: 1, kind: 'earcon', t, text: earconName(h.cls), pan: panFor(h.bearing), reason: h.key + ' sev ' + h.sev + ' @ ' + r.toFixed(2) + ' m' });
      }
      if (this.speechFree(t)) { const c = this.nextSpeech(t, hazards); if (c) cues.push(c); }
      if (this.request !== null && t - this.request > 4) this.request = null;
      return cues;
    }
    nextSpeech(t, hazards) {
      if (this.faultQ.length) {
        const f = this.faultQ.shift();
        return this.speech(t, 1, FAULT_TEXT[f] || f.replace(/_/g, ' '), 'fault ' + f);
      }
      if (this.request !== null) {
        this.request = null;
        const ranked = hazards.slice().sort((a, b) => b.imp - a.imp).slice(0, 3);
        if (!ranked.length) return { pr: 3, kind: 'earcon', t, text: 'none', reason: 'request, no hazards (never "clear")' };
        for (const h of ranked) this.announced.set(h.key, { t, range: h.range, bearing: h.bearing });
        return this.speech(t, 3, ranked.map(hazardPhrase).join('; '), 'button A', panFor(ranked[0].bearing) / 2);
      }
      if (t < this.mutedUntil) return null;
      let best = null;
      for (const h of hazards) if (h.track !== null && this.worth(h, t) && (!best || h.imp > best.imp)) best = h;
      if (!best) return null;
      this.announced.set(best.key, { t, range: best.range, bearing: best.bearing });
      return this.speech(t, 2, hazardPhrase(best), 'new ' + best.key, panFor(best.bearing) / 2);
    }
    worth(h, t) {
      if (h.cls === null) return false;
      if (!PROACTIVE.has(h.cls) && h.sev < 2) return false;
      if (h.range !== null && h.range > 5) return false;
      const p = this.announced.get(h.key);
      if (!p) return true;
      if (h.range !== null && p.range !== null && h.range <= p.range / 2) return true;
      if (Math.abs(h.bearing - p.bearing) > 30) return true;
      return t - p.t >= 10;
    }
  }

  // ------------------------------------------------------------------ the whole system
  const HOSTS = {
    laptop: { label: 'Laptop CPU · YOLO26n 640 · 43 ms (measured)', infer: 0.043 },
    pi_ncnn: { label: 'Pi 5 · NCNN · 67 ms (published)', infer: 0.067 },
    pi_torch: { label: 'Pi 5 · PyTorch · 299 ms (published)', infer: 0.299 },
  };

  class System {
    constructor(opts) {
      this.opts = Object.assign({ scenario: 'route', sensor: 'fusion', host: 'laptop', lux: 5000, target: 'white', walkSpeed: 1.2, react: true, noisy: true, seed: 7 }, opts || {});
      this.reset();
    }
    reset() {
      const o = this.opts;
      this.world = buildWorld(o.scenario);
      this.sensor = SENSORS[o.sensor];
      this.T = 0;
      const lx = LINE[o.scenario] || 0;
      this.walker = { x: lx, y: 0, speed: 0, targetX: lx, line: lx, pitch: 0, phase: 0, done: false };
      this.mcu = new VirtualMcu(this.sensor, o.seed);
      this.split = new Splitter();
      this.linkStats = { frames: 0, bad: 0, gaps: 0, lastSeq: null };
      this.hostAlive = true; this.cameraFault = false;
      this.host = {
        range: null, pitch: 0, mode: MODE.STANDALONE, faults: 0, threat: [0, 0, 0], minMm: [NO_OBS, NO_OBS, NO_OBS],
        uptime: 0, lastHbRx: null, buttons: [], tracker: new IouTracker(), hazardsT: new HazardTracker(), arbiter: new Arbiter(),
        dets: [], detBatch: null, inferBusyUntil: 0, pendingBatch: null, lastFrameT: null, startT: null,
        lastUptime: null, restartUntil: 0, faults_: new Set(), hazards: [], hostHbTx: 0,
      };
      this.nextCam = 0; this.nextTick = 0;
      this.cues = []; this.newCues = [];
      this.events = [];
      this.report = new Map();
      this.collided = new Set();
      for (const ob of this.world.obstacles) if (ob.kind !== 'cabinetBody') this.report.set(ob.id, { name: ob.name, warnedAt: null, how: null, collided: false, passed: false, beside: !!ob.beside, glass: ob.glass });
    }
    setOpt(k, v) { this.opts[k] = v; if (k === 'sensor') { this.sensor = SENSORS[v]; this.mcu.sensor = this.sensor; this.mcu.state = newSafetyState(); } }
    origin() { return [this.walker.x, this.walker.y, 1.6]; }
    pressButton(b) { this.mcu.press(b === 'B' ? 1 : 0, b === 'A_LONG' ? 2 : 1); }

    stepWorld(dt) {
      const w = this.walker, T = this.T;
      // walker: walk, react to the vibration motors (slow down + step aside), finish at the end
      const thr = this.mcu.last ? this.mcu.last.threat : [0, 0, 0];
      let target = this.opts.walkSpeed;
      if (this.opts.react && this.mcu.last && !this.mcu.tofFault) {
        // A user feeling the motors: left motor = max(L, C), right motor = max(R, C).
        const l = thr[0], c = thr[1], r = thr[2], mins = this.mcu.last.min_mm;
        if (c >= 2 || l >= 3 || r >= 3) {
          target = c >= 3 && mins[1] < 800 ? 0 : 0.35; // stop when it is right in front
          const lim = this.world.walls.length && w.y < CORRIDOR_END ? [-0.95, 0.98] : [-2.2, 2.2];
          if (this._side === undefined) {
            this._side = r > l ? -1 : l > r ? 1 : mins[0] > mins[2] ? -1 : 1;
          }
          this._sideT = T;
          // keep stepping sideways until the centre clears; at a wall, try the other way
          w.targetX = clamp(w.x + this._side * 0.6, lim[0], lim[1]);
          if ((this._side < 0 && w.x <= lim[0] + 0.03) || (this._side > 0 && w.x >= lim[1] - 0.03)) this._side = -this._side;
        } else if (r >= 1 && r > l) w.targetX = Math.max(-0.95, w.targetX - 0.5 * dt);
        else if (l >= 1 && l > r) w.targetX = Math.min(0.98, w.targetX + 0.5 * dt);
        else if (c === 0 && l === 0 && r === 0 && T - (this._sideT || -9) > 2) { w.targetX += (w.line - w.targetX) * Math.min(1, 0.7 * dt); this._side = undefined; }
      }
      if (w.y >= this.world.length) { target = 0; w.done = true; }
      w.speed += clamp(target - w.speed, -2.5 * dt, 1.5 * dt);
      w.y += w.speed * dt;
      w.x += clamp(w.targetX - w.x, -0.8 * dt, 0.8 * dt);
      w.phase += w.speed * dt * 1.8;
      w.pitch = w.speed > 0.1 ? 1.5 * Math.sin(2 * Math.PI * 1.8 * T) : 0;
      // moving obstacles
      for (const ob of this.world.obstacles) {
        if (ob.kind !== 'person') continue;
        if (!ob.active && ob.spawnAt !== undefined && w.y >= ob.spawnAt) {
          ob.active = true; const y0 = w.y + 11;
          ob.lo[1] = y0; ob.hi[1] = y0 + 0.3;
        }
        if (!ob.active) { ob.hidden = true; continue; }
        ob.hidden = false;
        const gap = ob.lo[1] - w.y;
        const vy = gap > 0.6 ? -1.1 : 0;
        const tx = gap < 3.5 ? w.x - 0.9 : ob.baseX;
        const cx = (ob.lo[0] + ob.hi[0]) / 2;
        const nx = cx + clamp(tx - cx, -0.8 * dt, 0.8 * dt);
        ob.lo[0] = nx - 0.25; ob.hi[0] = nx + 0.25;
        ob.lo[1] += vy * dt; ob.hi[1] += vy * dt;
        ob.walking = vy !== 0;
      }
      // collisions (walker = 0.22 m radius cylinder up to 1.85 m)
      for (const ob of this.world.obstacles) {
        if (ob.hidden || ob.kind === 'cabinetBody') continue;
        const hit = w.x + 0.22 > ob.lo[0] && w.x - 0.22 < ob.hi[0] && w.y + 0.12 > ob.lo[1] && w.y - 0.12 < ob.hi[1] && ob.lo[2] < 1.85;
        if (hit && !this.collided.has(ob.id)) {
          this.collided.add(ob.id);
          const rep = this.report.get(ob.id); if (rep) rep.collided = true;
          this.events.push({ t: T, kind: 'collision', text: 'Collision: ' + ob.name + (ob.glass ? ' (light passes through glass)' : '') });
        }
        const rep = this.report.get(ob.id);
        if (rep && !rep.passed && ob.hi[1] < w.y - 0.3) rep.passed = true;
      }
    }

    // Credit an alert to the obstacle it was about: the nearest one ahead in the walking
    // corridor (vibration, earcons), or the nearest object of the spoken class (speech).
    noteWarning(how, cls) {
      const w = this.walker;
      let best = null;
      for (const ob of this.world.obstacles) {
        if (ob.hidden || ob.kind === 'cabinetBody') continue;
        const ahead = ob.lo[1] - w.y;
        const inCorr = ob.hi[0] > w.x - 0.75 && ob.lo[0] < w.x + 0.75 && ob.hi[2] > 0.3;
        const ok = cls ? ob.cls === cls && ahead > -0.2 && ahead < 8 : inCorr && ahead > -0.1 && ahead < 2.8;
        if (ok && (!best || ahead < best.ahead)) best = { ob, ahead };
      }
      if (!best) return;
      const rep = this.report.get(best.ob.id);
      if (rep && rep.warnedAt === null && !rep.collided) { rep.warnedAt = Math.max(0, best.ahead); rep.how = how; }
    }

    // Credit an MCU warning to the obstacle it is about: for each threatened sector, the
    // obstacle whose nearest point sits at that sector's distance and inside its bearings.
    creditVibration(res) {
      const o = this.origin(), w = this.walker;
      const single = this.sensor.kind === 'cone' || this.sensor.kind === 'beam';
      const spans = single ? [null, [-12, 12], null] : [[-30, -4.6], [-6.6, 6.6], [4.6, 30]];
      for (let s = 0; s < 3; s++) {
        if (res.threat[s] < 1 || !spans[s] || res.min_mm[s] === NO_OBS) continue;
        const dS = res.min_mm[s] / 1000;
        for (const ob of this.world.obstacles) {
          if (ob.hidden || ob.kind === 'cabinetBody') continue;
          const p = [0, 1, 2].map((k) => clamp(o[k], ob.lo[k], ob.hi[k]));
          const v = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
          const dist = Math.hypot(v[0], v[1], v[2]);
          const bearing = Math.atan2(v[0], Math.max(1e-6, v[1])) / DEG;
          if (Math.abs(dist - dS) > 0.35 || bearing < spans[s][0] || bearing > spans[s][1]) continue;
          const rep = this.report.get(ob.id);
          if (rep && rep.warnedAt === null && !rep.collided) { rep.warnedAt = Math.max(0, ob.lo[1] - w.y); rep.how = 'vibration'; }
        }
      }
    }

    hostTick(t) {
      const h = this.host;
      if (h.startT === null) h.startT = t;
      // faults (port of pipeline.py)
      const faults = new Set();
      const linkOk = h.lastHbRx !== null && t - h.lastHbRx < 0.5;
      if (t - h.startT >= 3) {
        if (!linkOk) faults.add('link_lost');
        else {
          if (h.lastUptime !== null && h.uptime + 1000 < h.lastUptime) h.restartUntil = t + 3;
          h.lastUptime = h.uptime;
          const stale = this.sensor.kind !== 'none' && (h.range === null || t - h.range.t > 0.2 || (h.faults & FAULT.TOF_STALE));
          if (stale) faults.add('range_fault');
        }
        if (t < h.restartUntil) faults.add('mcu_restart');
        if (h.lastFrameT === null || t - h.lastFrameT > 1.0) faults.add('camera_fault');
      }
      const fresh = h.range && t - h.range.t <= 0.2 && linkOk && !faults.has('range_fault');
      let range = null;
      if (fresh) {
        if (h.range.kind === 'grid') {
          const status = h.range.dist.map((d, i) => (h.range.valid[i] ? 5 : NO_TARGET));
          range = { kind: 'grid', t: h.range.t, dist_m: h.range.dist.map((d) => d / 1000), classes: classify(h.range.dist, status, h.pitch, SAFETY_CFG) };
        } else range = h.range;
      }
      const batch = h.detBatch && t - h.detBatch.t <= 0.5 ? h.detBatch : null;
      const obs = fuse(batch ? batch.dets : [], range, t);
      const hazards = h.hazardsT.update(obs, t);
      const cues = h.arbiter.step(t, hazards, h.buttons, faults);
      h.buttons = [];
      h.hazards = hazards; h.faults_ = faults; h.hostRange = range;
      for (const c of cues) {
        if (batch && (c.pr === 2 || c.pr === 0)) c.latency = t - batch.t + 0.001;
        this.cues.push(c); this.newCues.push(c);
        if (c.kind === 'haptic') this.toMcu(MSG.HAPTIC_CMD, { mask: c.mask, pattern: PAT.CONT, intensity: 255, duration_ms: 400 });
        if (c.kind === 'speech' && c.pr === 2) this.noteWarning('speech', c.text.split(',')[0]);
        else if (c.kind === 'earcon' && c.pr === 1) this.noteWarning('earcon');
      }
      if (this.cues.length > 200) this.cues.splice(0, this.cues.length - 200);
      this.toMcu(MSG.HOST_HB, { host_ms: Math.round(t * 1000) >>> 0 });
    }
    toMcu(type, msg) {
      if (!this.hostAlive) return;
      this.host.hostHbTx = (this.host.hostHbTx + 1) & 0xff;
      this.mcu.receive(encodeFrame(type, this.host.hostHbTx, payloadOf(Object.assign({ type }, msg))), this.T * 1000);
    }
    ingest(bytes, t) {
      const h = this.host;
      for (const f of this.split.feed(bytes)) {
        const m = decodeFrame(f);
        if (!m) { this.linkStats.bad++; continue; }
        if (this.linkStats.lastSeq !== null) this.linkStats.gaps += (m.seq - this.linkStats.lastSeq - 1) & 0xff;
        this.linkStats.lastSeq = m.seq; this.linkStats.frames++;
        if (!this.hostAlive) continue; // a crashed host reads nothing
        if (m.type === MSG.HEARTBEAT) { h.mode = m.mode; h.faults = m.faults; h.uptime = m.uptime_ms; h.lastHbRx = t; }
        else if (m.type === MSG.RANGE) h.range = { kind: 'grid', t, dist: m.dist, valid: m.status.map((s) => VALID.has(s)) };
        else if (m.type === MSG.SAFETY) {
          h.threat = m.threat; h.minMm = m.min_mm;
          if (this.sensor.kind === 'cone' || this.sensor.kind === 'beam') {
            const d = m.min_mm[1];
            h.range = { kind: 'single', t, d_m: d === NO_OBS ? null : d / 1000, half: (this.sensor.cone || this.sensor.beam) / 2, src: this.sensor.kind === 'cone' ? 'ultra' : 'lidar' };
          }
        } else if (m.type === MSG.IMU) h.pitch = quatToPitch(m.q);
        else if (m.type === MSG.BUTTON) h.buttons.push(m.button === 1 ? 'B' : m.event === 2 ? 'A_LONG' : 'A');
      }
    }
    // camera + detector: latest frame wins; the detector is busy for its inference time
    cameraStep(t) {
      const h = this.host;
      if (this.cameraFault) return;
      h.lastFrameT = t;
      if (!this.hostAlive) return;
      if (t < h.inferBusyUntil) return; // frame dropped: detector still busy
      const dets = this.oracleDetect();
      const infer = HOSTS[this.opts.host].infer;
      h.inferBusyUntil = t + infer;
      h.pendingBatch = { t, ready: t + infer + 0.004, raw: dets };
    }
    // Sunlight only matters outdoors: the corridor part of the route has no sun.
    lux() { const indoors = this.world.walls.length && this.walker.y < CORRIDOR_END; return indoors ? 0 : this.opts.lux; }
    // Perfect boxes for labelled objects (person, chair) in view and not hidden behind
    // something opaque, missed when smaller than ~18 px tall. YOLO stand-in: SIMULATED.
    oracleDetect() {
      const o = this.origin(), pitch = this.walker.pitch - SAFETY_CFG.mount_tilt_deg;
      const out = [];
      for (const ob of this.world.obstacles) {
        if (!ob.cls || ob.hidden) continue;
        const b = projectBox(ob, o, pitch);
        if (!b) continue;
        if (b[3] - b[1] < 18) continue;
        const c = [(ob.lo[0] + ob.hi[0]) / 2, (ob.lo[1] + ob.hi[1]) / 2, (ob.lo[2] + ob.hi[2]) / 2];
        const v = [c[0] - o[0], c[1] - o[1], c[2] - o[2]], n = Math.hypot(...v);
        const hit = raycast(this.world, o, v.map((x) => x / n), { optical: true });
        if (hit.what !== ob.id && hit.t < n - 0.3) continue; // occluded
        out.push({ cls: ob.cls, conf: 0.86, box: b, id: ob.id });
      }
      return out;
    }

    step(dt) {
      const end = this.T + dt;
      const STEP = 0.005;
      while (this.T < end - 1e-9) {
        const h = Math.min(STEP, end - this.T);
        this.stepWorld(h);
        this.T += h;
        const t = this.T;
        const env = { world: this.world, origin: this.origin(), pitch: this.walker.pitch, lux: this.lux(), target: this.opts.target, noisy: this.opts.noisy, onThreat: this._onThreat || (this._onThreat = (res) => this.creditVibration(res)) };
        const bytes = this.mcu.step(Math.round(t * 1000), env);
        if (bytes.length) this.ingest(bytes, t);
        if (t >= this.nextCam) { this.nextCam = t + 1 / 15; this.cameraStep(t); }
        const pb = this.host.pendingBatch;
        if (pb && t >= pb.ready && this.hostAlive) {
          const tracked = this.host.tracker.update(pb.raw, pb.t);
          this.host.detBatch = { t: pb.t, dets: tracked.map((d) => enrich(d, pb.t)), raw: pb.raw };
          this.host.pendingBatch = null;
        }
        if (t >= this.nextTick) { this.nextTick = t + 0.05; if (this.hostAlive) this.hostTick(t); }
      }
    }
  }

  // project an obstacle box into the 640x480 head camera, or null if not visible
  function projectBox(ob, o, camPitch) {
    const xs = [];
    for (const x of [ob.lo[0], ob.hi[0]]) for (const y of [ob.lo[1], ob.hi[1]]) for (const z of [ob.lo[2], ob.hi[2]]) {
      const rel = [x - o[0], z - o[2], y - o[1]]; // right, up, forward
      const c = rotatePitch(rel, -camPitch);
      if (c[2] < 0.25) return null;
      xs.push([CAM.cx + CAM.fx * c[0] / c[2], CAM.cy - CAM.fy * c[1] / c[2]]);
    }
    const x1 = Math.min(...xs.map((p) => p[0])), x2 = Math.max(...xs.map((p) => p[0]));
    const y1 = Math.min(...xs.map((p) => p[1])), y2 = Math.max(...xs.map((p) => p[1]));
    if (x2 < 0 || x1 >= CAM.w || y2 < 0 || y1 >= CAM.h) return null;
    return [Math.max(0, x1), Math.max(0, y1), Math.min(CAM.w - 1, x2), Math.min(CAM.h - 1, y2)];
  }

  const FS = {
    DEG, CENTRES, ZONE_RAYS, CAM, SAFETY_CFG, SENSORS, HOSTS, Z, NO_OBS, NO_TARGET, MSG, PAT, MODE, FAULT,
    clockHour, distanceBand, rotatePitch, rayFromAngles, toWorld, maxRange, interpLog, crc16, cobsEncode, cobsDecode,
    encodeFrame, decodeFrame, frameRaw, payloadOf, classify, safetyUpdate, newSafetyState, closingSpeed, levelOf,
    patternOn, Haptics, System, buildWorld, raycast, projectBox, hazardPhrase, assertNoReassurance, CORRIDOR_END, LINE, Splitter,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = FS;
  root.FS = FS;
})(typeof globalThis !== 'undefined' ? globalThis : this);
