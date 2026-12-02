/* 4Sight v2 demo: three.js stage. Draws the simulated world from logic.js.
 * Sim frame (x right, y forward, z up) -> three.js (x, z, -y).
 */
(function () {
  'use strict';
  const FS = window.FS;
  const T3 = window.THREE;
  const V = (x, y, z) => new T3.Vector3(x, z, -y);
  const DEG = Math.PI / 180;

  // ------------------------------------------------------------------ textures
  function canvasTex(w, h, draw, repeat) {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    draw(c.getContext('2d'), w, h);
    const t = new T3.CanvasTexture(c);
    t.wrapS = t.wrapT = T3.RepeatWrapping;
    if (repeat) t.repeat.set(repeat[0], repeat[1]);
    t.anisotropy = 4;
    return t;
  }
  function noise(ctx, w, h, a, n) {
    for (let i = 0; i < n; i++) {
      ctx.fillStyle = `rgba(${Math.random() < 0.5 ? '0,0,0' : '255,255,255'},${Math.random() * a})`;
      ctx.fillRect(Math.random() * w, Math.random() * h, 2, 2);
    }
  }
  const TEX = {
    tiles: () => canvasTex(512, 512, (g, w, h) => {
      g.fillStyle = '#b9bcc0'; g.fillRect(0, 0, w, h); noise(g, w, h, 0.05, 6000);
      g.strokeStyle = 'rgba(60,64,70,0.35)'; g.lineWidth = 3;
      for (let i = 0; i <= 2; i++) { g.beginPath(); g.moveTo(i * w / 2, 0); g.lineTo(i * w / 2, h); g.stroke(); g.beginPath(); g.moveTo(0, i * h / 2); g.lineTo(w, i * h / 2); g.stroke(); }
    }, [2.5, 16]),
    slabs: () => canvasTex(512, 512, (g, w, h) => {
      g.fillStyle = '#8f8d88'; g.fillRect(0, 0, w, h); noise(g, w, h, 0.08, 9000);
      g.strokeStyle = 'rgba(40,40,40,0.45)'; g.lineWidth = 4;
      for (let i = 0; i <= 4; i++) { g.beginPath(); g.moveTo(0, i * h / 4); g.lineTo(w, i * h / 4); g.stroke(); }
      g.beginPath(); g.moveTo(w / 2, 0); g.lineTo(w / 2, h); g.stroke();
    }, [1.6, 14]),
    grass: () => canvasTex(256, 256, (g, w, h) => {
      g.fillStyle = '#34452f'; g.fillRect(0, 0, w, h);
      for (let i = 0; i < 4000; i++) { g.fillStyle = `hsl(${95 + Math.random() * 25},${25 + Math.random() * 20}%,${18 + Math.random() * 14}%)`; g.fillRect(Math.random() * w, Math.random() * h, 1.5, 3); }
    }, [30, 30]),
    tactile: () => canvasTex(128, 128, (g, w, h) => {
      g.fillStyle = '#d9a21b'; g.fillRect(0, 0, w, h);
      g.fillStyle = '#f0bd34';
      for (let x = 0; x < 6; x++) for (let y = 0; y < 6; y++) { g.beginPath(); g.arc(11 + x * 21, 11 + y * 21, 6, 0, Math.PI * 2); g.fill(); }
    }, [8, 1]),
    wall: () => canvasTex(256, 256, (g, w, h) => { g.fillStyle = '#d9d5cd'; g.fillRect(0, 0, w, h); noise(g, w, h, 0.03, 3000); }, [8, 1]),
    sign: () => canvasTex(256, 256, (g, w, h) => {
      g.fillStyle = '#1f5fa8'; g.fillRect(0, 0, w, h);
      g.fillStyle = '#fff'; g.font = 'bold 120px sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText('P', w / 2, h / 2 + 6);
    }),
  };

  // ------------------------------------------------------------------ mannequin
  function mat(color, opts) { return new T3.MeshStandardMaterial(Object.assign({ color, roughness: 0.75, metalness: 0.0 }, opts || {})); }
  function mannequin(colors, withGear) {
    const g = new T3.Group();
    const skin = mat(colors.skin), top = mat(colors.top), legs = mat(colors.legs), shoe = mat('#1d2126');
    const hipL = new T3.Group(), hipR = new T3.Group();
    hipL.position.set(-0.1, 0.92, 0); hipR.position.set(0.1, 0.92, 0);
    for (const hip of [hipL, hipR]) {
      const leg = new T3.Mesh(new T3.CapsuleGeometry(0.068, 0.72, 4, 10), legs);
      leg.position.y = -0.44; leg.castShadow = true; hip.add(leg);
      const foot = new T3.Mesh(new T3.BoxGeometry(0.1, 0.07, 0.24), shoe);
      foot.position.set(0, -0.88, -0.05); foot.castShadow = true; hip.add(foot);
      g.add(hip);
    }
    const torso = new T3.Mesh(new T3.CapsuleGeometry(0.17, 0.42, 6, 14), top);
    torso.position.y = 1.2; torso.scale.set(1, 1, 0.72); torso.castShadow = true; g.add(torso);
    const neck = new T3.Mesh(new T3.CylinderGeometry(0.05, 0.06, 0.1, 10), skin); neck.position.y = 1.5; g.add(neck);
    const head = new T3.Mesh(new T3.SphereGeometry(0.115, 24, 18), skin);
    head.position.y = 1.62; head.scale.set(0.92, 1.08, 1); head.castShadow = true; g.add(head);
    const shL = new T3.Group(), shR = new T3.Group();
    shL.position.set(-0.22, 1.4, 0); shR.position.set(0.22, 1.4, 0);
    for (const sh of [shL, shR]) {
      const arm = new T3.Mesh(new T3.CapsuleGeometry(0.052, 0.55, 4, 10), top);
      arm.position.y = -0.3; arm.castShadow = true; sh.add(arm);
      const hand = new T3.Mesh(new T3.SphereGeometry(0.05, 12, 10), skin); hand.position.y = -0.62; sh.add(hand);
      g.add(sh);
    }
    const parts = { hipL, hipR, shL, shR, head };
    if (withGear) {
      // glasses + head unit (ToF window, camera), haptic motors on the temples
      const frameMat = mat('#15181d', { roughness: 0.35 });
      const front = new T3.Mesh(new T3.BoxGeometry(0.2, 0.045, 0.02), frameMat); front.position.set(0, 1.635, -0.112); g.add(front);
      for (const s of [-1, 1]) {
        const temple = new T3.Mesh(new T3.BoxGeometry(0.012, 0.018, 0.2), frameMat); temple.position.set(s * 0.1, 1.645, -0.02); g.add(temple);
        const lens = new T3.Mesh(new T3.BoxGeometry(0.075, 0.035, 0.004), mat('#3a4a5a', { roughness: 0.1, metalness: 0.4, transparent: true, opacity: 0.7 }));
        lens.position.set(s * 0.048, 1.632, -0.122); g.add(lens);
      }
      const unit = new T3.Mesh(new T3.BoxGeometry(0.05, 0.026, 0.024), mat('#1c2026', { roughness: 0.4 })); unit.position.set(0, 1.668, -0.122); g.add(unit);
      const win = new T3.Mesh(new T3.PlaneGeometry(0.018, 0.012), new T3.MeshBasicMaterial({ color: '#a08bff' })); win.position.set(-0.01, 1.668, -0.1345); g.add(win);
      const lensC = new T3.Mesh(new T3.CylinderGeometry(0.006, 0.006, 0.006, 14), new T3.MeshBasicMaterial({ color: '#46c2e8' }));
      lensC.rotation.x = Math.PI / 2; lensC.position.set(0.013, 1.668, -0.135); g.add(lensC);
      const motorMat = [new T3.MeshStandardMaterial({ color: '#3a3f47', emissive: '#000' }), new T3.MeshStandardMaterial({ color: '#3a3f47', emissive: '#000' })];
      const motors = [-1, 1].map((s, i) => { const m = new T3.Mesh(new T3.CylinderGeometry(0.016, 0.016, 0.008, 16), motorMat[i]); m.rotation.z = Math.PI / 2; m.position.set(s * 0.108, 1.645, 0.0); g.add(m); return m; });
      // white cane with red band
      const cane = new T3.Group(); cane.position.set(0.22, 0.83, -0.12);
      const shaft = new T3.Mesh(new T3.CylinderGeometry(0.009, 0.009, 1.25, 8), mat('#f2f2f2', { roughness: 0.4 }));
      shaft.position.y = -0.62; cane.add(shaft);
      const band = new T3.Mesh(new T3.CylinderGeometry(0.0095, 0.0095, 0.25, 8), mat('#c62a2a')); band.position.y = -1.05; cane.add(band);
      cane.rotation.x = 0.8; g.add(cane);
      // pocket unit + cable
      const pocket = new T3.Mesh(new T3.BoxGeometry(0.1, 0.16, 0.035), mat('#2b313a', { roughness: 0.5 })); pocket.position.set(-0.19, 0.95, 0.05); g.add(pocket);
      const curve = new T3.CatmullRomCurve3([new T3.Vector3(-0.1, 1.64, 0.06), new T3.Vector3(-0.13, 1.5, 0.12), new T3.Vector3(-0.2, 1.25, 0.12), new T3.Vector3(-0.2, 1.03, 0.07)]);
      g.add(new T3.Mesh(new T3.TubeGeometry(curve, 20, 0.006, 6), mat('#111')));
      Object.assign(parts, { motors, motorMat, cane, unit });
    }
    g.userData.parts = parts;
    return g;
  }
  function animateWalk(g, phase, moving) {
    const p = g.userData.parts, a = moving ? 0.45 : 0;
    p.hipL.rotation.x = Math.sin(phase) * a; p.hipR.rotation.x = -Math.sin(phase) * a;
    p.shL.rotation.x = -Math.sin(phase) * a * 0.6;
    p.shR.rotation.x = p.cane ? -0.25 : Math.sin(phase) * a * 0.6;
    if (p.cane) p.cane.rotation.z = Math.sin(phase * 0.5) * 0.35; // the cane sweeps the ground ahead
  }

  // ------------------------------------------------------------------ stage
  class Stage {
    constructor(canvas) {
      this.canvas = canvas;
      this.renderer = new T3.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.shadowMap.enabled = true;
      this.renderer.shadowMap.type = T3.PCFSoftShadowMap;
      this.renderer.outputEncoding = T3.sRGBEncoding;
      this.renderer.toneMapping = T3.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.05;
      this.scene = new T3.Scene();
      this.camera = new T3.PerspectiveCamera(50, 16 / 9, 0.05, 200);
      this.headCam = new T3.PerspectiveCamera(FS.CAM.vfov, FS.CAM.w / FS.CAM.h, 0.05, 80);
      this.orbit = { theta: 0.38, phi: 0.88, r: 5.4, dragging: false }; // behind-right, above the corridor walls
      this.view = 'chase';
      this.show = { rays: true, frustum: true, pip: true };
      this.pip = { x: 0, y: 0, w: 0, h: 0 };
      this.initLights();
      this.initControls();
      this.dyn = new T3.Group(); this.scene.add(this.dyn);
      this.sensorViz = new T3.Group(); this.scene.add(this.sensorViz);
      this.initSensorViz();
    }
    initLights() {
      this.scene.background = new T3.Color('#1a2433');
      this.scene.fog = new T3.Fog('#1a2433', 22, 70);
      this.hemi = new T3.HemisphereLight('#c9d8ff', '#3b3426', 0.75);
      this.scene.add(this.hemi);
      const sun = new T3.DirectionalLight('#fff3df', 1.6);
      sun.castShadow = true;
      sun.shadow.mapSize.set(2048, 2048);
      const sc = sun.shadow.camera; sc.left = -9; sc.right = 9; sc.top = 9; sc.bottom = -9; sc.near = 1; sc.far = 40;
      sun.shadow.bias = -0.0005;
      this.scene.add(sun); this.scene.add(sun.target);
      this.sun = sun;
    }
    initControls() {
      const c = this.canvas;
      let last = null;
      c.addEventListener('pointerdown', (e) => { if (this.inPip(e)) return; last = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId); });
      c.addEventListener('pointermove', (e) => {
        if (!last) return;
        const dx = e.clientX - last[0], dy = e.clientY - last[1];
        last = [e.clientX, e.clientY];
        if (this.view === 'chase') {
          this.orbit.theta -= dx * 0.006;
          this.orbit.phi = Math.max(0.25, Math.min(1.5, this.orbit.phi - dy * 0.005));
        }
      });
      const end = () => { last = null; };
      c.addEventListener('pointerup', end); c.addEventListener('pointercancel', end);
      c.addEventListener('wheel', (e) => { if (this.view !== 'chase') return; e.preventDefault(); this.orbit.r = Math.max(2.2, Math.min(18, this.orbit.r * (1 + Math.sign(e.deltaY) * 0.08))); }, { passive: false });
    }
    inPip(e) {
      if (!this.show.pip) return false;
      const r = this.canvas.getBoundingClientRect();
      const x = e.clientX - r.left, y = r.bottom - e.clientY;
      return x >= this.pip.x && x <= this.pip.x + this.pip.w && y >= this.pip.y && y <= this.pip.y + this.pip.h;
    }
    initSensorViz() {
      const N = 64;
      const g = new T3.BufferGeometry();
      g.setAttribute('position', new T3.BufferAttribute(new Float32Array(N * 6), 3));
      g.setAttribute('color', new T3.BufferAttribute(new Float32Array(N * 6), 3));
      this.rays = new T3.LineSegments(g, new T3.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.55, depthWrite: false }));
      this.rays.frustumCulled = false;
      const pg = new T3.BufferGeometry();
      pg.setAttribute('position', new T3.BufferAttribute(new Float32Array(N * 3), 3));
      pg.setAttribute('color', new T3.BufferAttribute(new Float32Array(N * 3), 3));
      this.dots = new T3.Points(pg, new T3.PointsMaterial({ size: 0.07, vertexColors: true, sizeAttenuation: true, transparent: true, depthWrite: false }));
      this.dots.frustumCulled = false;
      const fg = new T3.BufferGeometry();
      fg.setAttribute('position', new T3.BufferAttribute(new Float32Array(16 * 3), 3));
      this.tofFrustum = new T3.LineSegments(fg, new T3.LineBasicMaterial({ color: '#a08bff', transparent: true, opacity: 0.45 }));
      this.tofFrustum.frustumCulled = false;
      const cg = new T3.BufferGeometry();
      cg.setAttribute('position', new T3.BufferAttribute(new Float32Array(16 * 3), 3));
      this.camFrustum = new T3.LineSegments(cg, new T3.LineBasicMaterial({ color: '#46c2e8', transparent: true, opacity: 0.4 }));
      this.camFrustum.frustumCulled = false;
      this.cone = new T3.Mesh(new T3.ConeGeometry(1, 1, 32, 1, true), new T3.MeshBasicMaterial({ color: '#5fd4a0', transparent: true, opacity: 0.16, side: T3.DoubleSide, depthWrite: false }));
      this.coneRing = new T3.Mesh(new T3.TorusGeometry(1, 0.012, 6, 40), new T3.MeshBasicMaterial({ color: '#5fd4a0' }));
      const lg = new T3.BufferGeometry(); lg.setAttribute('position', new T3.BufferAttribute(new Float32Array(6), 3));
      this.laser = new T3.Line(lg, new T3.LineBasicMaterial({ color: '#ff5d6c' }));
      this.laser.frustumCulled = false;
      this.laserDot = new T3.Mesh(new T3.SphereGeometry(0.035, 12, 8), new T3.MeshBasicMaterial({ color: '#ff5d6c' }));
      for (const o of [this.rays, this.dots, this.tofFrustum, this.camFrustum, this.cone, this.coneRing, this.laser, this.laserDot]) this.sensorViz.add(o);
    }

    // ---------------------------------------------------------------- world
    build(sys) {
      this.scene.remove(this.dyn);
      this.dyn = new T3.Group(); this.scene.add(this.dyn);
      const W = sys.world, D = this.dyn, indoor = W.walls.length > 0;
      this.meshes = new Map();
      const add = (m, shadow = true) => { if (shadow) { m.castShadow = true; m.receiveShadow = true; } D.add(m); return m; };
      // ground
      const grass = add(new T3.Mesh(new T3.PlaneGeometry(140, 140), mat('#3a4a33', { map: TEX.grass() })), false);
      grass.rotation.x = -Math.PI / 2; grass.position.copy(V(0, 30, -0.01)); grass.receiveShadow = true;
      const walkStart = indoor ? FS.CORRIDOR_END : -6;
      const walk = add(new T3.Mesh(new T3.PlaneGeometry(3.4, 60), mat('#8f8d88', { map: TEX.slabs(), roughness: 0.92 })), false);
      walk.rotation.x = -Math.PI / 2; walk.position.copy(V(0.2, walkStart + 30, 0.002)); walk.receiveShadow = true;
      const road = add(new T3.Mesh(new T3.PlaneGeometry(7, 140), mat('#2a2c30', { roughness: 0.95 })), false);
      road.rotation.x = -Math.PI / 2; road.position.copy(V(-5.6, 30, 0.003)); road.receiveShadow = true;
      for (let y = walkStart; y < walkStart + 60; y += 6) {
        const dash = add(new T3.Mesh(new T3.PlaneGeometry(0.12, 2.2), new T3.MeshBasicMaterial({ color: '#c9c3a5' })), false);
        dash.rotation.x = -Math.PI / 2; dash.position.copy(V(-5.6, y, 0.006));
      }
      const curb = add(new T3.Mesh(new T3.BoxGeometry(0.18, 0.12, 60), mat('#a7a49c')));
      curb.position.copy(V(-1.6, walkStart + 30, 0.06));
      if (indoor) {
        const floor = add(new T3.Mesh(new T3.PlaneGeometry(2.5, FS.CORRIDOR_END + 3), mat('#b9bcc0', { map: TEX.tiles(), roughness: 0.45, metalness: 0.05 })), false);
        floor.rotation.x = -Math.PI / 2; floor.position.copy(V(0, (FS.CORRIDOR_END - 3) / 2, 0.004)); floor.receiveShadow = true;
        const wallMat = mat('#d9d5cd', { map: TEX.wall(), roughness: 0.9 });
        for (const wv of W.walls) {
          const m = add(new T3.Mesh(new T3.BoxGeometry(wv.hi[0] - wv.lo[0], wv.hi[2] - wv.lo[2], wv.hi[1] - wv.lo[1]), wallMat));
          m.position.copy(V((wv.lo[0] + wv.hi[0]) / 2, (wv.lo[1] + wv.hi[1]) / 2, (wv.lo[2] + wv.hi[2]) / 2));
          const base = add(new T3.Mesh(new T3.BoxGeometry(0.02, 0.1, wv.hi[1] - wv.lo[1]), mat('#5d636b')));
          base.position.copy(V(wv.lo[0] < 0 ? wv.hi[0] + 0.01 : wv.lo[0] - 0.01, (wv.lo[1] + wv.hi[1]) / 2, 0.05));
        }
        // tactile warning strip and door frame at the glass door
        const tac = add(new T3.Mesh(new T3.PlaneGeometry(2.5, 0.4), mat('#d9a21b', { map: TEX.tactile(), roughness: 0.6 })), false);
        tac.rotation.x = -Math.PI / 2; tac.position.copy(V(0, 12.55, 0.006));
        const frameM = mat('#3b4049', { roughness: 0.4, metalness: 0.6 });
        for (const x of [-1.25, 0.6, 1.25]) { const post = add(new T3.Mesh(new T3.BoxGeometry(0.06, 2.4, 0.08), frameM)); post.position.copy(V(x, 13.02, 1.2)); }
        const header = add(new T3.Mesh(new T3.BoxGeometry(2.56, 0.3, 0.1), frameM)); header.position.copy(V(0, 13.02, 2.35));
        const above = add(new T3.Mesh(new T3.BoxGeometry(2.8, 0.25, 0.12), wallMat)); above.position.copy(V(0, 13.02, 2.6));
      }
      // scenery: background buildings, a street lamp
      const bmat = mat('#2b3442', { roughness: 0.9 });
      for (let i = 0; i < 9; i++) {
        const hgt = 5 + ((i * 37) % 9);
        const b = add(new T3.Mesh(new T3.BoxGeometry(6, hgt, 7), bmat), false);
        b.position.copy(V(-13 - (i % 2) * 3, 10 + i * 8, hgt / 2));
        const b2 = add(new T3.Mesh(new T3.BoxGeometry(5, hgt * 0.8, 6), bmat), false);
        b2.position.copy(V(9 + (i % 3), 18 + i * 8, hgt * 0.4));
      }
      // obstacles
      for (const ob of W.obstacles) this.meshes.set(ob.id, this.obstacleMesh(ob));
      // user
      this.user = mannequin({ skin: '#c99b7a', top: '#2f5d62', legs: '#2c3038' }, true);
      this.user.traverse((m) => { if (m.isMesh) m.castShadow = true; });
      D.add(this.user);
      this.lastSys = sys;
    }
    obstacleMesh(ob) {
      const D = this.dyn;
      const cx = (ob.lo[0] + ob.hi[0]) / 2, cy = (ob.lo[1] + ob.hi[1]) / 2;
      const g = new T3.Group();
      const shadowAll = () => g.traverse((m) => { if (m.isMesh) { m.castShadow = true; m.receiveShadow = true; } });
      if (ob.id === 'chair') {
        const wood = mat('#6b4a33', { roughness: 0.6 }), fabric = mat('#3f5a7a');
        const seat = new T3.Mesh(new T3.BoxGeometry(0.46, 0.06, 0.44), fabric); seat.position.set(0, 0.46, 0); g.add(seat);
        const back = new T3.Mesh(new T3.BoxGeometry(0.46, 0.44, 0.05), fabric); back.position.set(0, 0.7, 0.2); g.add(back);
        for (const [x, z] of [[-0.2, -0.18], [0.2, -0.18], [-0.2, 0.18], [0.2, 0.18]]) { const l = new T3.Mesh(new T3.BoxGeometry(0.04, 0.46, 0.04), wood); l.position.set(x, 0.23, z); g.add(l); }
        g.position.copy(V(cx, cy, 0)); g.rotation.y = 0.35;
      } else if (ob.id === 'cabinetBody') {
        const m = new T3.Mesh(new T3.BoxGeometry(ob.hi[0] - ob.lo[0], ob.hi[2] - ob.lo[2], ob.hi[1] - ob.lo[1]), mat('#7c5a3e', { roughness: 0.55 }));
        g.add(m); g.position.copy(V(cx, cy, (ob.lo[2] + ob.hi[2]) / 2));
      } else if (ob.id === 'cabinet') {
        const len = ob.doorLen, door = new T3.Mesh(new T3.BoxGeometry(len, ob.hi[2] - ob.lo[2], 0.02), mat('#8d6a4a', { roughness: 0.5 }));
        door.position.x = -len / 2; g.add(door);
        const knob = new T3.Mesh(new T3.SphereGeometry(0.018, 10, 8), mat('#c9c9c9', { metalness: 0.8, roughness: 0.3 })); knob.position.set(-len + 0.05, 0, -0.02); g.add(knob);
        g.position.copy(V(ob.hinge[0], ob.hinge[1], (ob.lo[2] + ob.hi[2]) / 2));
        g.rotation.y = -ob.doorAngle * DEG;
      } else if (ob.id === 'glass') {
        const m = new T3.Mesh(new T3.BoxGeometry(ob.hi[0] - ob.lo[0], ob.hi[2] - ob.lo[2], 0.012),
          new T3.MeshStandardMaterial({ color: '#bfe6ff', transparent: true, opacity: 0.16, roughness: 0.05, metalness: 0.2, depthWrite: false }));
        m.renderOrder = 2; g.add(m);
        const edge = new T3.LineSegments(new T3.EdgesGeometry(new T3.BoxGeometry(ob.hi[0] - ob.lo[0], ob.hi[2] - ob.lo[2], 0.012)), new T3.LineBasicMaterial({ color: '#9fd6ff', transparent: true, opacity: 0.5 }));
        g.add(edge);
        const sticker = new T3.Mesh(new T3.PlaneGeometry(0.8, 0.05), new T3.MeshBasicMaterial({ color: '#e8eef5', transparent: true, opacity: 0.55 }));
        sticker.position.set(0, -0.0, -0.008); g.add(sticker);
        g.position.copy(V(cx, cy, (ob.lo[2] + ob.hi[2]) / 2));
      } else if (ob.id === 'branch') {
        const bark = mat('#4a3626', { roughness: 0.95 });
        const trunkX = ob.hi[0] + 0.55;
        const trunk = new T3.Mesh(new T3.CylinderGeometry(0.13, 0.19, 3.4, 12), bark); trunk.position.copy(V(trunkX, cy, 1.7)); D.add(trunk); trunk.castShadow = true;
        const len = trunkX - ob.lo[0] + 0.1;
        const limb = new T3.Mesh(new T3.CylinderGeometry(0.035, 0.07, len, 8), bark);
        limb.rotation.z = Math.PI / 2 - 0.12; limb.position.copy(V(trunkX - len / 2, cy, (ob.lo[2] + ob.hi[2]) / 2 + 0.02)); D.add(limb); limb.castShadow = true;
        const leaf = mat('#3d6b35', { roughness: 0.85, flatShading: true });
        for (let i = 0; i < 7; i++) {
          const s = 0.18 + (i % 3) * 0.06;
          const l = new T3.Mesh(new T3.IcosahedronGeometry(s, 0), leaf);
          l.position.copy(V(ob.lo[0] + 0.1 + i * (ob.hi[0] - ob.lo[0]) / 6, cy + ((i % 2) - 0.5) * 0.2, ob.lo[2] + 0.15 + (i % 3) * 0.08));
          l.castShadow = true; D.add(l);
        }
        for (let i = 0; i < 6; i++) {
          const l = new T3.Mesh(new T3.IcosahedronGeometry(0.6 + (i % 2) * 0.2, 1), leaf);
          l.position.copy(V(trunkX + (i % 3 - 1) * 0.5, cy + (i % 2 - 0.5) * 0.7, 3.2 + (i % 3) * 0.35)); l.castShadow = true; D.add(l);
        }
      } else if (ob.id === 'pole') {
        const pole = new T3.Mesh(new T3.CylinderGeometry(0.05, 0.05, 2.45, 12), mat('#8a9099', { metalness: 0.7, roughness: 0.35 }));
        pole.position.y = 1.225; g.add(pole);
        const sign = new T3.Mesh(new T3.BoxGeometry(0.42, 0.42, 0.02), mat('#ffffff', { map: TEX.sign() })); sign.position.set(0, 2.15, 0.06); g.add(sign);
        g.position.copy(V(cx, cy, 0));
      } else if (ob.kind === 'person') {
        const p = mannequin({ skin: '#a87a5c', top: '#8a3b3b', legs: '#2d3a4f' }, false);
        p.rotation.y = Math.PI; g.add(p);
        g.userData.mannequin = p;
        g.position.copy(V(cx, cy, 0));
      }
      shadowAll();
      D.add(g);
      return g;
    }

    // ---------------------------------------------------------------- per frame
    resize() {
      const c = this.canvas, w = c.clientWidth, h = c.clientHeight;
      if (c.width !== Math.round(w * this.renderer.getPixelRatio()) || c.height !== Math.round(h * this.renderer.getPixelRatio())) {
        this.renderer.setSize(w, h, false);
      }
      this.camera.aspect = w / Math.max(1, h); this.camera.updateProjectionMatrix();
      const pw = Math.round(Math.min(w * 0.34, 300)), ph = Math.round(pw * 3 / 4);
      this.pip = { x: w - pw - 12, y: 12, w: pw, h: ph };
    }
    update(sys, motors, lux) {
      const w = sys.walker, o = sys.origin();
      // user
      this.user.position.copy(V(w.x, w.y, 0));
      animateWalk(this.user, w.phase * 2.2, w.speed > 0.05);
      const P = this.user.userData.parts;
      P.motorMat.forEach((m, i) => { m.emissive.set(motors[i] ? '#ff3b4d' : '#000000'); m.emissiveIntensity = motors[i] ? 2.2 : 0; m.color.set(motors[i] ? '#ff6b78' : '#3a3f47'); });
      // obstacles that move
      for (const ob of sys.world.obstacles) {
        const g = this.meshes.get(ob.id);
        if (!g) continue;
        g.visible = !ob.hidden;
        if (ob.kind === 'person') {
          g.position.copy(V((ob.lo[0] + ob.hi[0]) / 2, (ob.lo[1] + ob.hi[1]) / 2, 0));
          ob._phase = (ob._phase || 0) + (ob.walking ? 0.12 : 0);
          animateWalk(g.userData.mannequin, ob._phase, !!ob.walking);
        }
      }
      // sunlight: brighter, warmer sky outdoors as the slider rises
      const outdoorK = Math.min(1, Math.log10(1 + lux) / 5);
      this.sun.intensity = 0.9 + 1.6 * outdoorK;
      this.hemi.intensity = 0.55 + 0.45 * outdoorK;
      const sky = new T3.Color('#16202d').lerp(new T3.Color('#6f93bf'), outdoorK);
      this.scene.background = sky; this.scene.fog.color = sky;
      this.sun.position.copy(V(w.x + 6, w.y - 4, 12)); this.sun.target.position.copy(V(w.x, w.y + 3, 0));
      this.updateSensorViz(sys);
      this.updateCamera(sys);
    }
    updateSensorViz(sys) {
      const last = sys.mcu.last, sensor = sys.sensor, o = sys.origin();
      const pitch = sys.walker.pitch, tilt = FS.SAFETY_CFG.mount_tilt_deg;
      const showGrid = this.show.rays && last && last.grid && !sys.mcu.tofFault;
      this.rays.visible = this.dots.visible = !!showGrid;
      const bore = pitch - tilt;
      const dir = (az, el, b) => FS.toWorld(FS.rotatePitch(FS.rayFromAngles(az, el), b));
      if (showGrid) {
        const pos = this.rays.geometry.attributes.position.array, col = this.rays.geometry.attributes.color.array;
        const dp = this.dots.geometry.attributes.position.array, dc = this.dots.geometry.attributes.color.array;
        const g = last.grid, cls = last.classes, c = new T3.Color();
        for (let i = 0; i < 64; i++) {
          const r = Math.floor(i / 8), cc = i % 8;
          const d = dir(FS.CENTRES[cc], -FS.CENTRES[r], bore);
          const valid = g.status[i] === 5 || g.status[i] === 9;
          const len = valid ? g.dist[i] / 1000 : last.rangeM;
          const end = V(o[0] + d[0] * len, o[1] + d[1] * len, o[2] + d[2] * len), st = V(o[0], o[1], o[2]);
          pos.set([st.x, st.y, st.z, end.x, end.y, end.z], i * 6);
          if (!valid) c.set('#2e3546');
          else if (cls[i] === FS.Z.GROUND) c.set('#6b7686');
          else if (cls[i] === FS.Z.OVERHEAD) c.set('#5c7fa3');
          else { const k = Math.min(1, g.dist[i] / 3500); c.setHSL(0.0 + 0.72 * k, 0.9, 0.6); }
          col.set([c.r * 0.35, c.g * 0.35, c.b * 0.35, c.r, c.g, c.b], i * 6);
          if (valid) { dp.set([end.x, end.y, end.z], i * 3); dc.set([c.r, c.g, c.b], i * 3); }
          else { dp.set([0, -100, 0], i * 3); }
        }
        this.rays.geometry.attributes.position.needsUpdate = this.rays.geometry.attributes.color.needsUpdate = true;
        this.dots.geometry.attributes.position.needsUpdate = this.dots.geometry.attributes.color.needsUpdate = true;
      }
      // ToF field-of-view pyramid
      const gridSensor = sensor.kind === 'grid' || sensor.kind === 'fusion';
      this.tofFrustum.visible = this.show.frustum && gridSensor && !!last;
      if (this.tofFrustum.visible) {
        const L = last.rangeM || 3, arr = this.tofFrustum.geometry.attributes.position.array, st = V(o[0], o[1], o[2]);
        const corners = [[-22.5, 22.5], [22.5, 22.5], [22.5, -22.5], [-22.5, -22.5]].map(([a, e]) => { const d = dir(a, e, bore); return V(o[0] + d[0] * L, o[1] + d[1] * L, o[2] + d[2] * L); });
        let k = 0;
        for (let i = 0; i < 4; i++) { arr.set([st.x, st.y, st.z, corners[i].x, corners[i].y, corners[i].z], k); k += 6; }
        for (let i = 0; i < 4; i++) { const a = corners[i], b = corners[(i + 1) % 4]; arr.set([a.x, a.y, a.z, b.x, b.y, b.z], k); k += 6; }
        this.tofFrustum.geometry.attributes.position.needsUpdate = true;
      }
      // camera frustum
      this.camFrustum.visible = this.show.frustum;
      if (this.camFrustum.visible) {
        const L = 2.4, arr = this.camFrustum.geometry.attributes.position.array, st = V(o[0], o[1], o[2]);
        const h = FS.CAM.hfov / 2, v = FS.CAM.vfov / 2;
        const corners = [[-h, v], [h, v], [h, -v], [-h, -v]].map(([a, e]) => { const d = FS.toWorld(FS.rotatePitch([Math.tan(a * DEG), Math.tan(e * DEG), 1].map((x, _, q) => x / Math.hypot(...q)), bore)); return V(o[0] + d[0] * L, o[1] + d[1] * L, o[2] + d[2] * L); });
        let k = 0;
        for (let i = 0; i < 4; i++) { arr.set([st.x, st.y, st.z, corners[i].x, corners[i].y, corners[i].z], k); k += 6; }
        for (let i = 0; i < 4; i++) { const a = corners[i], b = corners[(i + 1) % 4]; arr.set([a.x, a.y, a.z, b.x, b.y, b.z], k); k += 6; }
        this.camFrustum.geometry.attributes.position.needsUpdate = true;
      }
      // ultrasonic cone and LiDAR beam (level-mounted forward sensors)
      const fwdBore = pitch;
      const ultra = sensor.kind === 'cone' ? last && last.single : sensor.kind === 'fusion' ? last && last.ultra : null;
      const coneSensor = sensor.kind === 'cone' ? sensor : FS.SENSORS.mb1240;
      this.cone.visible = this.coneRing.visible = this.show.rays && !!ultra && !sys.mcu.tofFault;
      if (this.cone.visible) {
        const L = Math.max(0.3, Math.min(ultra.t, FS.maxRange(coneSensor, 0, 'white')));
        const half = coneSensor.cone / 2 * DEG, rad = Math.tan(half) * L;
        const d = dir(0, 0, fwdBore), axis = V(d[0], d[1], d[2]).normalize();
        this.cone.scale.set(rad, L, rad);
        const tip = V(o[0], o[1], o[2]);
        this.cone.position.copy(tip.clone().add(axis.clone().multiplyScalar(L / 2)));
        this.cone.quaternion.setFromUnitVectors(new T3.Vector3(0, -1, 0), axis);
        this.coneRing.scale.set(rad, rad, rad);
        this.coneRing.position.copy(tip.clone().add(axis.clone().multiplyScalar(L)));
        this.coneRing.quaternion.setFromUnitVectors(new T3.Vector3(0, 0, 1), axis);
        this.coneRing.material.color.set(ultra.d !== FS.NO_OBS ? '#7df0bb' : '#2f6b52');
      }
      const lidar = sensor.kind === 'beam' ? last && last.single : sensor.kind === 'fusion' ? last && last.lidar : null;
      this.laser.visible = this.laserDot.visible = this.show.rays && !!lidar && !sys.mcu.tofFault;
      if (this.laser.visible) {
        const d = dir(0, 0, fwdBore), L = Math.min(lidar.t, 12);
        const st = V(o[0], o[1], o[2]), en = V(o[0] + d[0] * L, o[1] + d[1] * L, o[2] + d[2] * L);
        this.laser.geometry.attributes.position.array.set([st.x, st.y, st.z, en.x, en.y, en.z]);
        this.laser.geometry.attributes.position.needsUpdate = true;
        this.laserDot.position.copy(en); this.laserDot.visible = lidar.d !== FS.NO_OBS;
      }
    }
    updateCamera(sys) {
      const w = sys.walker;
      const head = V(w.x, w.y, 1.6);
      if (this.view === 'first') {
        const p = (w.pitch - 4) * DEG;
        this.camera.position.copy(V(w.x, w.y + 0.05, 1.62));
        this.camera.lookAt(V(w.x, w.y + 5 * Math.cos(p), 1.62 + 5 * Math.sin(p)));
        this.user.visible = false;
      } else {
        this.user.visible = true;
        const target = V(w.x * 0.6, w.y + 2.4, 1.0);
        const { theta, phi, r } = this.orbit;
        const off = new T3.Vector3(Math.sin(phi) * Math.sin(theta) * r, Math.cos(phi) * r, Math.sin(phi) * Math.cos(theta) * r);
        const want = target.clone().add(off);
        if (!this._cam) this._cam = want.clone(); else this._cam.lerp(want, 0.18);
        this.camera.position.copy(this._cam);
        this.camera.lookAt(target);
      }
      // the head camera (picture-in-picture): same intrinsics and tilt as logic.js
      const bore = (w.pitch - FS.SAFETY_CFG.mount_tilt_deg) * DEG;
      this.headCam.position.copy(head);
      this.headCam.lookAt(V(w.x, w.y + Math.cos(bore), 1.6 + Math.sin(bore)));
      void head;
    }
    render() {
      const r = this.renderer, c = this.canvas;
      r.setScissorTest(false);
      r.setViewport(0, 0, c.clientWidth, c.clientHeight);
      r.render(this.scene, this.camera);
      if (this.show.pip) {
        const { x, y, w, h } = this.pip;
        const wasVisible = this.user.visible, rv = this.sensorViz.visible;
        this.user.visible = false; this.sensorViz.visible = false;
        r.setScissorTest(true); r.setScissor(x, y, w, h); r.setViewport(x, y, w, h);
        r.render(this.scene, this.headCam);
        r.setScissorTest(false);
        this.user.visible = wasVisible; this.sensorViz.visible = rv;
      }
    }
  }

  // ------------------------------------------------------------------ product view
  class ProductView {
    constructor(canvas, labelsEl) {
      this.canvas = canvas; this.labelsEl = labelsEl;
      this.renderer = new T3.WebGLRenderer({ canvas, antialias: true, alpha: true });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.outputEncoding = T3.sRGBEncoding;
      this.renderer.toneMapping = T3.ACESFilmicToneMapping;
      this.scene = new T3.Scene();
      this.camera = new T3.PerspectiveCamera(32, 1, 0.01, 20);
      this.scene.add(new T3.HemisphereLight('#dfe8ff', '#30281f', 0.9));
      const key = new T3.DirectionalLight('#ffffff', 1.4); key.position.set(1.5, 2, 2.5); this.scene.add(key);
      const rim = new T3.DirectionalLight('#a08bff', 0.7); rim.position.set(-2, 1, -2); this.scene.add(rim);
      this.explode = 0.35; this.rot = { y: -0.6, x: 0.32 }; this.auto = true;
      this.parts = []; this.build(); this.controls();
    }
    part(key, label, mesh, home, dir) { mesh.position.copy(home); this.scene.add(mesh); this.parts.push({ key, label, mesh, home: home.clone(), dir: dir.clone() }); return mesh; }
    build() {
      const S = this.scene;
      const frameM = mat('#1b1f26', { roughness: 0.32, metalness: 0.1 });
      const g = new T3.Group();
      // front frame: two rims and a bridge
      for (const s of [-1, 1]) {
        const rim = new T3.Mesh(new T3.TorusGeometry(0.026, 0.0032, 10, 40), frameM); rim.scale.set(1.25, 0.9, 1); rim.position.set(s * 0.034, 0, 0); g.add(rim);
        const lens = new T3.Mesh(new T3.CircleGeometry(0.026, 40), mat('#4b6177', { transparent: true, opacity: 0.35, roughness: 0.05, metalness: 0.4 })); lens.scale.set(1.25, 0.9, 1); lens.position.set(s * 0.034, 0, -0.001); g.add(lens);
        const temple = new T3.Mesh(new T3.BoxGeometry(0.004, 0.006, 0.14), frameM); temple.position.set(s * 0.067, 0.004, 0.07); g.add(temple);
        const tip = new T3.Mesh(new T3.BoxGeometry(0.004, 0.03, 0.006), frameM); tip.position.set(s * 0.067, -0.01, 0.14); tip.rotation.x = 0.4; g.add(tip);
      }
      const bridge = new T3.Mesh(new T3.BoxGeometry(0.014, 0.004, 0.004), frameM); bridge.position.set(0, 0.012, 0); g.add(bridge);
      S.add(g); this.frame = g;
      const v = (x, y, z) => new T3.Vector3(x, y, z);
      // head unit parts
      const tof = new T3.Group();
      const pcb = new T3.Mesh(new T3.BoxGeometry(0.024, 0.012, 0.003), mat('#1d6b3a', { roughness: 0.6 })); tof.add(pcb);
      const chip = new T3.Mesh(new T3.BoxGeometry(0.0064, 0.003, 0.0016), mat('#111')); chip.position.z = -0.002; tof.add(chip);
      const winM = new T3.Mesh(new T3.PlaneGeometry(0.0022, 0.0015), new T3.MeshBasicMaterial({ color: '#a08bff' })); winM.position.set(-0.0012, 0, -0.0029); tof.add(winM);
      this.part('tof', 'VL53L5CX / L8CX 8×8 ToF', tof, v(0, 0.026, -0.004), v(0, 1, -0.4));
      const cam = new T3.Group();
      const cb = new T3.Mesh(new T3.BoxGeometry(0.016, 0.016, 0.006), mat('#262b33')); cam.add(cb);
      const lens = new T3.Mesh(new T3.CylinderGeometry(0.004, 0.0045, 0.006, 20), mat('#0b0d10', { metalness: 0.6, roughness: 0.2 })); lens.rotation.x = Math.PI / 2; lens.position.z = -0.005; cam.add(lens);
      this.part('cam', 'USB UVC camera, ~70° HFOV', cam, v(-0.072, 0.008, 0.004), v(-1, 0.3, -0.5));
      const imu = new T3.Mesh(new T3.BoxGeometry(0.004, 0.012, 0.016), mat('#1d6b3a')); this.part('imu', 'LSM6DSOX IMU (head pitch)', imu, v(0.07, 0.006, 0.03), v(1, 0.4, 0));
      const mL = new T3.Mesh(new T3.CylinderGeometry(0.005, 0.005, 0.003, 20), mat('#9aa3ad', { metalness: 0.8, roughness: 0.3 })); mL.rotation.z = Math.PI / 2;
      this.part('motorL', 'Vibration motor L', mL, v(-0.07, 0.004, 0.085), v(-1, -0.2, 0.2));
      const mR = mL.clone(); this.part('motorR', 'Vibration motor R', mR, v(0.07, 0.004, 0.085), v(1, -0.2, 0.2));
      const pico = new T3.Group();
      const pp = new T3.Mesh(new T3.BoxGeometry(0.004, 0.0105, 0.051), mat('#1e7a3e', { roughness: 0.55 })); pico.add(pp);
      const rp = new T3.Mesh(new T3.BoxGeometry(0.0045, 0.007, 0.007), mat('#111')); rp.position.z = 0.004; pico.add(rp);
      this.part('pico', 'Pico 2 (RP2350) safety MCU', pico, v(0.072, -0.004, 0.07), v(1.3, -0.5, 0.4));
      const bone = new T3.Mesh(new T3.CapsuleGeometry(0.006, 0.012, 4, 12), mat('#2f353d')); bone.rotation.x = Math.PI / 2;
      this.part('bone', 'Bone-conduction pad (wired audio)', bone, v(-0.068, -0.014, 0.12), v(-1, -1, 0.5));
      // cable to the pocket unit
      const curve = new T3.CatmullRomCurve3([v(0.068, -0.004, 0.14), v(0.085, -0.04, 0.16), v(0.12, -0.085, 0.12), v(0.15, -0.105, 0.075)]);
      const cable = new T3.Mesh(new T3.TubeGeometry(curve, 30, 0.0022, 8), mat('#0e1013'));
      this.part('cable', 'One USB cable (MCU + camera)', cable, v(0, 0, 0), v(0.2, -0.3, 0.2));
      const pocket = new T3.Group();
      const pi = new T3.Mesh(new T3.BoxGeometry(0.085, 0.056, 0.004), mat('#1e7a3e')); pocket.add(pi);
      const soc = new T3.Mesh(new T3.BoxGeometry(0.015, 0.015, 0.003), mat('#9aa3ad', { metalness: 0.7, roughness: 0.3 })); soc.position.z = -0.0035; pocket.add(soc);
      const fan = new T3.Mesh(new T3.CylinderGeometry(0.016, 0.016, 0.008, 24), mat('#111')); fan.rotation.x = Math.PI / 2; fan.position.set(0.02, 0.005, -0.007); pocket.add(fan);
      const usb = new T3.Mesh(new T3.BoxGeometry(0.014, 0.016, 0.008), mat('#a9b1bb', { metalness: 0.7 })); usb.position.set(0.045, -0.015, -0.002); pocket.add(usb);
      this.part('pi', 'Raspberry Pi 5 + active cooler', pocket, v(0.17, -0.12, 0.06), v(0.5, -0.7, 0));
      const bank = new T3.Mesh(new T3.BoxGeometry(0.07, 0.14, 0.024), mat('#3a3f47', { roughness: 0.4 }));
      this.part('bank', 'USB-C power bank, 10 000 mAh', bank, v(0.27, -0.13, 0.06), v(1, -0.5, 0));
    }
    controls() {
      let last = null;
      this.canvas.addEventListener('pointerdown', (e) => { last = [e.clientX, e.clientY]; this.auto = false; this.canvas.setPointerCapture(e.pointerId); });
      this.canvas.addEventListener('pointermove', (e) => { if (!last) return; this.rot.y += (e.clientX - last[0]) * 0.008; this.rot.x = Math.max(-0.6, Math.min(1.2, this.rot.x + (e.clientY - last[1]) * 0.006)); last = [e.clientX, e.clientY]; });
      const end = () => { last = null; };
      this.canvas.addEventListener('pointerup', end); this.canvas.addEventListener('pointercancel', end);
    }
    frame_(dt, highlight) {
      const c = this.canvas, w = c.clientWidth, h = c.clientHeight;
      if (!w || !h) return;
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
      if (this.auto) this.rot.y += dt * 0.25;
      const R = 0.62;
      const center = new T3.Vector3(0.1, -0.06, 0.06);
      this.camera.position.set(center.x + Math.sin(this.rot.y) * Math.cos(this.rot.x) * R, center.y + Math.sin(this.rot.x) * R, center.z - Math.cos(this.rot.y) * Math.cos(this.rot.x) * R);
      this.camera.lookAt(center);
      const e = this.explode;
      for (const p of this.parts) {
        p.mesh.position.copy(p.home).addScaledVector(p.dir, e * 0.08);
        p.mesh.traverse((m) => { if (m.isMesh && m.material.emissive) { m.material.emissive.set(highlight === p.key ? '#3a2d80' : '#000'); } });
      }
      this.renderer.render(this.scene, this.camera);
      // labels
      const rect = c.getBoundingClientRect();
      for (const p of this.parts) {
        const el = this.labelsEl.querySelector(`[data-part="${p.key}"]`);
        if (!el) continue;
        const pos = new T3.Vector3(); p.mesh.getWorldPosition(pos);
        if (p.key === 'cable') pos.set(0.105, -0.065, 0.14).addScaledVector(p.dir, e * 0.08);
        pos.project(this.camera);
        const x = (pos.x * 0.5 + 0.5) * rect.width, y = (-pos.y * 0.5 + 0.5) * rect.height;
        el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
        el.classList.toggle('active', highlight === p.key);
      }
    }
  }

  window.FSScene = { Stage, ProductView };
})();
