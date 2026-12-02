/* 4Sight v2 demo: UI controller. Drives logic.js (simulation) and scene.js (3D). */
(function () {
  'use strict';
  const FS = window.FS;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const fmtM = (mm) => (mm === FS.NO_OBS ? '—' : (mm / 1000).toFixed(2) + ' m');

  if (!window.THREE) {
    $('hud').innerHTML = '<span class="pill bad">3D engine failed to load (three.js from jsDelivr). The panels below still work.</span>';
  }

  // ------------------------------------------------------------------ state
  const luxFromSlider = (v) => (v <= 0 ? 0 : Math.round(10 ** ((v / 100) * 5)));
  function luxLabel(l) {
    if (l === 0) return 'none (night)';
    const t = l >= 1000 ? (l / 1000).toFixed(l >= 10000 ? 0 : 1) + ' klux' : l + ' lux';
    const d = l < 1000 ? 'dusk' : l < 10000 ? 'overcast daylight' : l < 50000 ? 'bright day' : 'direct sun';
    return `${t} · ${d}`;
  }
  const opts = { scenario: 'route', sensor: 'fusion', host: 'laptop', lux: luxFromSlider(74), target: 'white', walkSpeed: 1.2, react: true };
  let sys = new FS.System(opts);
  let playing = true, speed = 1;
  let stage = null;
  try { if (window.THREE) { stage = new window.FSScene.Stage($('view')); stage.build(sys); } } catch (e) { console.error(e); stage = null; }

  // ------------------------------------------------------------------ audio
  const audio = {
    ctx: null, on: false,
    enable() {
      try { this.ctx = this.ctx || new (window.AudioContext || window.webkitAudioContext)(); this.ctx.resume(); } catch (e) { this.ctx = null; }
      this.on = true;
    },
    disable() { this.on = false; this.stop(); },
    earcon(name, pan) {
      if (!this.on || !this.ctx) return;
      const f = { obstacle: 880, person: 660, vehicle: 440, none: 523, mute: 392, unmute: 784 }[name] || 700;
      const tones = name === 'vehicle' ? [[f, 0, 0.06], [f * 1.5, 0.06, 0.06]] : [[f, 0, name === 'none' ? 0.13 : 0.08]];
      const c = this.ctx, t0 = c.currentTime + 0.01;
      for (const [freq, off, dur] of tones) {
        const o = c.createOscillator(), g = c.createGain();
        const p = c.createStereoPanner ? c.createStereoPanner() : null;
        o.type = 'sine'; o.frequency.value = freq;
        const peak = name === 'none' ? 0.12 : 0.22;
        g.gain.setValueAtTime(0, t0 + off);
        g.gain.linearRampToValueAtTime(peak, t0 + off + 0.01);
        g.gain.setValueAtTime(peak, t0 + off + dur - 0.012);
        g.gain.linearRampToValueAtTime(0, t0 + off + dur);
        o.connect(g);
        if (p) { p.pan.value = Math.max(-1, Math.min(1, pan || 0)); g.connect(p); p.connect(c.destination); } else g.connect(c.destination);
        o.start(t0 + off); o.stop(t0 + off + dur + 0.02);
      }
    },
    speak(text) {
      if (!this.on || !('speechSynthesis' in window)) return;
      try { const u = new SpeechSynthesisUtterance(text); u.rate = 1.12; u.pitch = 1; window.speechSynthesis.speak(u); } catch (e) { /* speech unavailable */ }
    },
    stop() { try { window.speechSynthesis && window.speechSynthesis.cancel(); } catch (e) { /* ignore */ } },
  };

  // ------------------------------------------------------------------ controls
  function setPressed(groupSel, el) { document.querySelectorAll(groupSel).forEach((b) => b.setAttribute('aria-pressed', String(b === el))); }
  const sensorSel = $('sensor');
  for (const s of Object.values(FS.SENSORS)) {
    const o = document.createElement('option'); o.value = s.key; o.textContent = s.key === 'fusion' ? s.label + ' (recommended)' : s.label; sensorSel.appendChild(o);
  }
  sensorSel.value = opts.sensor;
  const hostSel = $('host');
  for (const [k, h] of Object.entries(FS.HOSTS)) { const o = document.createElement('option'); o.value = k; o.textContent = h.label; hostSel.appendChild(o); }

  function restart() {
    sys = new FS.System(Object.assign({}, opts));
    if (stage) stage.build(sys);
    $('done').hidden = true; $('toast').hidden = true;
    logEl.innerHTML = ''; logCount = 0;
    hostDown = false; tofFault = false; camFault = false; syncFaultButtons();
    audio.stop();
    renderReport(true);
  }
  $('restart').onclick = restart;
  $('again').onclick = restart;
  $('play').onclick = () => { playing = !playing; $('play').textContent = playing ? 'Pause' : 'Play'; if (!playing) audio.stop(); };
  document.querySelectorAll('[data-speed]').forEach((b) => (b.onclick = () => { speed = +b.dataset.speed; setPressed('[data-speed]', b); }));
  $('scenario').onchange = (e) => { opts.scenario = e.target.value; restart(); };
  $('walkspeed').oninput = (e) => { opts.walkSpeed = +e.target.value; sys.opts.walkSpeed = opts.walkSpeed; $('walkspeed-v').textContent = opts.walkSpeed.toFixed(1) + ' m/s'; };
  $('react').onchange = (e) => { opts.react = e.target.checked; sys.opts.react = opts.react; };
  sensorSel.onchange = (e) => { opts.sensor = e.target.value; restart(); updateRangeNote(); renderSpec(); };
  hostSel.onchange = (e) => { opts.host = e.target.value; sys.opts.host = opts.host; };
  $('lux').oninput = (e) => { opts.lux = luxFromSlider(+e.target.value); sys.opts.lux = opts.lux; updateRangeNote(); };
  document.querySelectorAll('[data-target]').forEach((b) => (b.onclick = () => { opts.target = b.dataset.target; sys.opts.target = opts.target; setPressed('[data-target]', b); updateRangeNote(); }));
  function updateRangeNote() {
    $('lux-v').textContent = luxLabel(opts.lux);
    const s = FS.SENSORS[opts.sensor];
    const parts = s.kind === 'fusion' ? s.parts.map((k) => FS.SENSORS[k]) : [s];
    const txt = parts.filter((p) => p.kind !== 'none').map((p) => `${p.short}: ${FS.maxRange(p, 0, opts.target).toFixed(2)} m indoors, ${FS.maxRange(p, opts.lux, opts.target).toFixed(2)} m outside`).join(' · ');
    const extra = opts.lux > 5000 && parts.some((p) => p.kind === 'grid') ? ' ToF figures above 5 klux are extrapolated: ST publishes only dark and 5 klux.' : '';
    $('range-note').textContent = (txt || 'No range sensor: only the camera, which cannot see unlabelled obstacles.') + extra;
  }
  $('walkspeed-v').textContent = '1.2 m/s';
  updateRangeNote();

  $('b-a').onclick = () => sys.pressButton('A');
  $('b-b').onclick = () => sys.pressButton('B');
  $('b-long').onclick = () => sys.pressButton('A_LONG');
  let hostDown = false, tofFault = false, camFault = false;
  function syncFaultButtons() {
    $('f-host').textContent = hostDown ? 'Restart the host' : 'Crash the host'; $('f-host').classList.toggle('on', hostDown);
    $('f-tof').textContent = tofFault ? 'Clear ToF fault' : 'ToF fault'; $('f-tof').classList.toggle('on', tofFault);
    $('f-cam').textContent = camFault ? 'Clear camera fault' : 'Camera fault'; $('f-cam').classList.toggle('on', camFault);
  }
  $('f-host').onclick = () => {
    hostDown = !hostDown;
    sys.hostAlive = !hostDown;
    if (!hostDown) { sys.host.startT = null; sys.host.lastHbRx = null; } // reboot: 3 s grace before fault announcements
    else audio.stop();
    syncFaultButtons();
  };
  $('f-tof').onclick = () => { tofFault = !tofFault; sys.mcu.tofFault = tofFault; syncFaultButtons(); };
  $('f-cam').onclick = () => { camFault = !camFault; sys.cameraFault = camFault; syncFaultButtons(); };
  $('sound').onclick = () => {
    if (audio.on) { audio.disable(); $('sound').textContent = 'Turn sound on'; $('sound').classList.add('good'); }
    else { audio.enable(); $('sound').textContent = 'Sound on: earcons + speech'; $('sound').classList.remove('good'); audio.earcon('none', 0); }
  };
  $('show-rays').onchange = (e) => { if (stage) stage.show.rays = e.target.checked; };
  $('show-frustum').onchange = (e) => { if (stage) stage.show.frustum = e.target.checked; };
  $('show-pip').onchange = (e) => { if (stage) stage.show.pip = e.target.checked; };
  $('v-chase').onclick = () => { if (stage) stage.view = 'chase'; setPressed('#v-chase, #v-first', $('v-chase')); };
  $('v-first').onclick = () => { if (stage) stage.view = 'first'; setPressed('#v-chase, #v-first', $('v-first')); };
  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input, select, textarea') || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === ' ') { e.preventDefault(); $('play').click(); }
    else if (k === 'a') sys.pressButton('A');
    else if (k === 'm') sys.pressButton('B');
    else if (k === 'r') restart();
    else if (k === 'v') (stage && stage.view === 'chase' ? $('v-first') : $('v-chase')).click();
  });

  // ------------------------------------------------------------------ panels
  const sectorsEl = $('sectors');
  sectorsEl.innerHTML = ['Left', 'Centre', 'Right'].map((n, i) => `<div class="sector"><div class="lab"><span>${n}</span><span id="lv${i}">0</span></div><div class="meter" id="mt${i}"><i></i><i></i><i></i></div><div class="val" id="sv${i}">—</div></div>`).join('');
  const gridEl = document.createElement('div'); gridEl.className = 'grid8';
  const cells = [];
  for (let i = 0; i < 64; i++) { const d = document.createElement('div'); gridEl.appendChild(d); cells.push(d); }
  const singleEl = document.createElement('div'); singleEl.className = 'single';
  const logEl = $('log');
  let logCount = 0;
  const PAT_NAME = (lvl) => ['off', 'slow pulse', 'fast pulse', 'continuous'][lvl];

  function addLog(t, tag, cls, text, why) {
    const e = document.createElement('div'); e.className = 'e';
    e.innerHTML = `<span class="t">${t.toFixed(1)} s</span><span class="pr ${cls}">${esc(tag)}</span><span>${esc(text)}<span class="why">${esc(why || '')}</span></span>`;
    logEl.prepend(e);
    if (++logCount > 60) { logEl.lastChild.remove(); logCount--; }
  }

  function zoneColor(mm) {
    const k = Math.min(1, mm / 3500);
    return `hsl(${Math.round(4 + 255 * k)} 85% 62%)`;
  }

  function updatePanels() {
    const m = sys.mcu, last = m.last, h = sys.host;
    const modeEl = $('mcu-mode');
    modeEl.textContent = m.mode === FS.MODE.STANDALONE ? 'STANDALONE' : 'NORMAL';
    modeEl.className = 'chip ' + (m.mode === FS.MODE.STANDALONE ? 'warn' : 'ok');
    const threat = last && !(m.faults & FS.FAULT.TOF_STALE) ? last.threat : [0, 0, 0];
    for (let i = 0; i < 3; i++) {
      $('lv' + i).textContent = 'L' + threat[i];
      $('mt' + i).className = 'meter l' + threat[i];
      const mm = last ? last.min_mm[i] : FS.NO_OBS, cl = last ? last.closing[i] : 0;
      $('sv' + i).innerHTML = (m.faults & FS.FAULT.TOF_STALE) ? '<small>stale</small>' : `${fmtM(mm)}${cl >= 200 ? `<br><small>closing ${(cl / 1000).toFixed(1)} m/s</small>` : ''}`;
    }
    const lvl = [Math.max(threat[0], threat[1]), Math.max(threat[2], threat[1])];
    const faultPat = (m.faults & FS.FAULT.TOF_STALE) ? 'sensor-fault pattern' : (m.faults & FS.FAULT.HOST_LOST) ? 'host-lost pattern' : null;
    [['mL', 0], ['mR', 1]].forEach(([id, k]) => {
      $(id).classList.toggle('on', !!(m.motors && m.motors[k]));
      $(id + '-p').textContent = lvl[k] ? PAT_NAME(lvl[k]) : faultPat || 'off';
    });
    const hbAge = m.hostHb === null ? null : sys.T * 1000 - m.hostHb;
    const ls = sys.linkStats;
    $('mcu-kv').innerHTML = `<dt>Uptime</dt><dd>${(sys.T).toFixed(1)} s</dd><dt>Host heartbeat age</dt><dd>${hbAge === null ? 'never' : Math.round(hbAge) + ' ms'}</dd><dt>Head pitch (IMU)</dt><dd>${sys.walker.pitch.toFixed(1)}°</dd><dt>USB frames · bad · gaps</dt><dd>${ls.frames} · ${ls.bad} · ${ls.gaps}</dd>`;

    // range panel
    const s = sys.sensor, body = $('range-body');
    $('range-title').textContent = s.kind === 'grid' || s.kind === 'fusion' ? 'Range grid · 8×8' : s.kind === 'none' ? 'Range sensor' : 'Range · single reading';
    const lux = sys.lux();
    $('range-sub').textContent = `${s.short} · ${lux === 0 ? 'no sun' : luxLabel(lux)}`;
    if ((s.kind === 'grid' || s.kind === 'fusion') && last && last.grid) {
      if (body.firstChild !== gridEl) { body.innerHTML = ''; body.appendChild(gridEl); body.appendChild(singleEl); }
      const stale = m.faults & FS.FAULT.TOF_STALE;
      for (let i = 0; i < 64; i++) {
        const c = cells[i], st = last.grid.status[i], valid = st === 5 || st === 9, cls = last.classes[i];
        if (stale || !valid) { c.style.background = '#18202b'; c.className = 'inv'; c.textContent = ''; continue; }
        const mm = last.grid.dist[i];
        c.className = cls === FS.Z.GROUND ? 'g' : cls === FS.Z.OVERHEAD ? 'o' : '';
        c.style.background = cls === FS.Z.GROUND ? '#6b7686' : cls === FS.Z.OVERHEAD ? '#5c7fa3' : zoneColor(mm);
        c.textContent = (mm / 1000).toFixed(1);
      }
      if (s.kind === 'fusion') {
        const li = last.lidar, us = last.ultra;
        singleEl.innerHTML = `<div class="legend"><span><i style="background:var(--laser)"></i>LiDAR ${li && li.d !== FS.NO_OBS ? (li.d / 1000).toFixed(2) + ' m' : 'no return'}</span><span><i style="background:var(--sound)"></i>Ultrasonic ${us && us.d !== FS.NO_OBS ? (us.d / 1000).toFixed(2) + ' m' : 'no echo'}</span><span>ToF range now ${last.rangeM.toFixed(2)} m</span></div>`;
      } else singleEl.innerHTML = `<div class="legend"><span>Max range now ${last.rangeM.toFixed(2)} m</span></div>`;
    } else if (s.kind === 'cone' || s.kind === 'beam') {
      const one = last && last.single;
      body.innerHTML = '';
      const d = one && one.d !== FS.NO_OBS ? (one.d / 1000).toFixed(2) + ' m' : 'no echo';
      body.innerHTML = `<div class="single"><span class="big" style="color:${s.kind === 'cone' ? 'var(--sound)' : 'var(--laser)'}">${d}</span><span class="hint">One distance, ${s.kind === 'cone' ? `~${s.cone}° cone` : `${s.beam}° beam`}, ${s.hz} Hz. No left or right: it only feeds the centre sector. Range now ${last ? last.rangeM.toFixed(1) : '—'} m.</span></div>`;
    } else {
      body.innerHTML = '<p class="empty">No range sensor. The MCU has nothing to act on, so unlabelled obstacles (branches, poles, doors, glass) get no warning at all.</p>';
    }

    // host
    const chip = $('host-chip');
    const booting = !hostDown && h.startT !== null && sys.T - h.startT < 3;
    chip.textContent = hostDown ? 'CRASHED' : booting ? 'BOOTING' : 'RUNNING';
    chip.className = 'chip ' + (hostDown ? 'bad' : booting ? 'warn' : 'ok');
    $('host-sub').textContent = FS.HOSTS[opts.host].label.split('·')[0].trim();
    const hz = hostDown ? [] : h.hazards.slice().sort((a, b) => b.imp - a.imp).slice(0, 5);
    $('dets').innerHTML = hz.length ? hz.map((x) => `<div><span>${x.track ? '#' + x.track + ' ' : ''}${esc(x.cls || 'unknown obstacle')} · ${FS.clockHour(x.bearing)} o'clock</span><span>${x.range !== null ? x.range.toFixed(2) + ' m ' + x.src : 'no range'}${x.sev ? ' · sev ' + x.sev : ''}</span></div>`).join('') : '<span class="empty">Nothing tracked right now (this is not "clear")</span>';
    const faults = hostDown ? [] : [...h.faults_];
    $('host-kv').innerHTML = `<dt>Detector</dt><dd>YOLO26n stand-in, ${Math.round(FS.HOSTS[opts.host].infer * 1000)} ms</dd><dt>Last detections</dt><dd>${h.detBatch ? ((sys.T - h.detBatch.t) * 1000).toFixed(0) + ' ms old' : '—'}</dd><dt>Faults</dt><dd>${faults.length ? faults.join(', ') : 'none'}</dd>`;
  }

  // ------------------------------------------------------------------ HUD + PiP
  const pipCanvas = $('pip-overlay'), pipCtx = pipCanvas.getContext('2d');
  function updateHud() {
    const w = sys.walker, lux = sys.lux();
    const indoor = sys.world.walls.length && w.y < FS.CORRIDOR_END;
    const last = sys.mcu.last;
    const pills = [
      `<span class="pill warn">SIMULATED</span>`,
      `<span class="pill">${indoor ? 'Indoors' : 'Outdoors'} · <b>${lux === 0 ? 'no sun' : luxLabel(lux)}</b></span>`,
      `<span class="pill">${esc(sys.sensor.short)}${last && last.rangeM ? ` · range <b>${last.rangeM.toFixed(2)} m</b>` : ''}</span>`,
      `<span class="pill">Walked <b>${Math.max(0, w.y).toFixed(1)} m</b> · ${w.speed.toFixed(1)} m/s</span>`,
    ];
    if (hostDown) pills.push('<span class="pill bad">Host crashed: MCU standalone</span>');
    if (tofFault) pills.push('<span class="pill bad">ToF fault</span>');
    if (camFault) pills.push('<span class="pill bad">Camera fault</span>');
    $('hud').innerHTML = pills.join('');
  }
  function drawPip() {
    if (!stage || !stage.show.pip) { pipCanvas.hidden = true; return; }
    pipCanvas.hidden = false;
    const { x, y, w, h } = stage.pip, cv = $('view');
    const top = cv.clientHeight - y - h;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (pipCanvas.width !== Math.round(w * dpr)) { pipCanvas.width = Math.round(w * dpr); pipCanvas.height = Math.round(h * dpr); }
    pipCanvas.style.left = x + 'px'; pipCanvas.style.top = top + 'px'; pipCanvas.style.width = w + 'px'; pipCanvas.style.height = h + 'px';
    const g = pipCtx;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    g.strokeStyle = 'rgba(70,194,232,0.65)'; g.lineWidth = 1.5; g.strokeRect(0.75, 0.75, w - 1.5, h - 1.5);
    g.font = '600 10px "IBM Plex Mono", monospace';
    const label = (txt, px, py, bg, fg) => { const tw = g.measureText(txt).width + 8; g.fillStyle = bg; g.fillRect(px, py, tw, 15); g.fillStyle = fg; g.fillText(txt, px + 4, py + 11); };
    label('HEAD CAMERA · 70° · DETECTIONS', 6, 6, 'rgba(11,15,21,0.8)', '#9fdcf0');
    if (camFault || hostDown) {
      g.fillStyle = 'rgba(11,15,21,0.86)'; g.fillRect(0, 0, w, h);
      label(camFault ? 'NO SIGNAL · camera fault' : 'HOST DOWN · no detections', 10, h / 2 - 8, '#3a1219', '#ffc6cd');
      return;
    }
    const b = sys.host.detBatch;
    if (!b) return;
    const sx = w / FS.CAM.w, sy = h / FS.CAM.h;
    for (const d of b.dets) {
      const [x1, y1, x2, y2] = d.box;
      const hz = sys.host.hazards.find((q) => q.track !== null && q.track === d.track);
      g.strokeStyle = d.track ? '#4fd1a5' : '#f2c14e'; g.lineWidth = 2;
      g.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      const txt = `${d.track ? '#' + d.track + ' ' : ''}${d.cls} ${FS.clockHour(d.bearing)}h${hz && hz.range !== null ? ' ' + hz.range.toFixed(1) + 'm ' + hz.src : ''}`;
      label(txt, x1 * sx, Math.max(22, y1 * sy - 16), d.track ? '#0f2a20' : '#2c2410', d.track ? '#9ee6c8' : '#f2d48a');
    }
  }
  let toastTimer = null;
  function showToast(text) {
    const t = $('toast'); t.textContent = text; t.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.hidden = true), 3200);
    const f = $('flash'); f.classList.add('on'); setTimeout(() => f.classList.remove('on'), 120);
  }

  // ------------------------------------------------------------------ cues -> log + audio
  function handleCues() {
    for (const c of sys.newCues) {
      if (c.kind === 'speech') { addLog(c.t, 'P' + c.pr, 'p' + c.pr, '"' + c.text + '"', c.reason + (c.latency ? ` · capture→cue ${(c.latency * 1000).toFixed(0)} ms` : '')); audio.speak(c.text); }
      else if (c.kind === 'earcon') { addLog(c.t, 'P' + c.pr, 'p' + c.pr, (c.text === 'none' ? 'neutral tone' : c.text + ' earcon') + (c.pan !== undefined && c.text !== 'none' ? ` · pan ${c.pan >= 0 ? '+' : ''}${(c.pan || 0).toFixed(2)}` : ''), c.reason); audio.earcon(c.text, c.pan); }
      else if (c.kind === 'haptic') addLog(c.t, 'P0', 'p0', 'HAPTIC_CMD → MCU (' + ['', 'left', 'right', 'both'][c.mask] + ')', c.reason);
      else if (c.kind === 'stop_speech') { addLog(c.t, 'P0', 'p0', 'stop speech', c.reason); audio.stop(); }
    }
    sys.newCues = [];
    for (const e of sys.events) { addLog(e.t, '!', 'x', e.text, 'collision with the walker'); showToast(e.text); }
    sys.events = [];
  }

  // ------------------------------------------------------------------ run report
  let reportStamp = 0;
  function renderReport(force) {
    const now = performance.now();
    if (!force && now - reportStamp < 700) return;
    reportStamp = now;
    const rows = [];
    for (const [id, r] of sys.report) {
      const ob = sys.world.obstacles.find((o) => o.id === id);
      const indoor = ob && sys.world.walls.length && ob.lo[1] < FS.CORRIDOR_END;
      const where = `${indoor ? 'Indoors' : 'Outdoors'}${r.beside ? ', beside the path' : id === 'person' ? ', walking toward you' : ', in the walking line'}`;
      let at = '—', ch = '—', out;
      if (r.warnedAt !== null) { at = r.warnedAt.toFixed(1) + ' m'; ch = r.how === 'vibration' ? 'vibration (MCU)' : r.how; }
      if (r.collided) out = `<span class="cell-miss">Collision${r.warnedAt === null ? `: not seen by ${esc(sys.sensor.short)}` : ' after a late warning'}</span>`;
      else if (r.passed) out = r.warnedAt !== null ? (r.warnedAt >= 2.0 ? '<span class="cell-ok">Avoided, warned in time</span>' : '<span class="cell-late">Avoided, late warning</span>') : r.beside ? '<span class="cell-na">Passed beside, no alert needed</span>' : '<span class="cell-na">Passed, no alert</span>';
      else out = '<span class="cell-na">Not reached yet</span>';
      rows.push(`<tr><td>${esc(r.name)}</td><td>${where}</td><td class="num">${at}</td><td>${esc(ch)}</td><td>${out}</td></tr>`);
    }
    $('report-body').innerHTML = rows.join('') || '<tr><td colspan="5" class="cell-na">This scenario has no obstacles. Any alert here would be a false alarm.</td></tr>';
  }

  // ------------------------------------------------------------------ sensor benchmark
  const BENCH_ORDER = ['l5cx', 'l8cx', 'mb1240', 'hcsr04', 'tfmini', 'camera', 'fusion'];
  const BENCH_OBS = [['cabinet', 'Cabinet door'], ['glass', 'Glass door'], ['branch', 'Branch'], ['pole', 'Sign pole'], ['person', 'Person']];
  let benchRunning = false;
  $('bench-head').innerHTML = `<tr><th>Sensor</th>${BENCH_OBS.map(([, n]) => `<th class="num">${n}</th>`).join('')}<th class="num">Collisions</th></tr>`;
  async function runBench() {
    if (benchRunning) return;
    benchRunning = true;
    $('bench').disabled = true;
    const lux = opts.lux, target = opts.target;
    const rows = {};
    for (const key of BENCH_ORDER) {
      $('bench-status').textContent = `Walking the route with ${FS.SENSORS[key].short}…`;
      const s = new FS.System({ scenario: 'route', sensor: key, lux, target, react: true, host: 'laptop', seed: 11 });
      let n = 0;
      while (!s.walker.done && s.T < 70) {
        s.step(1 / 20); s.newCues = []; s.events = [];
        if (++n % 60 === 0) await new Promise((r) => setTimeout(r, 0));
      }
      rows[key] = s.report;
      renderBench(rows, lux, target);
    }
    $('bench-status').textContent = `Done: sunlight ${luxLabel(lux)}, ${target} target. Simulated, same safety logic for every sensor.`;
    benchRunning = false; $('bench').disabled = false;
  }
  function renderBench(rows, lux, target) {
    $('bench-body').innerHTML = BENCH_ORDER.filter((k) => rows[k]).map((k) => {
      const rep = rows[k];
      let hits = 0;
      const cellsH = BENCH_OBS.map(([id]) => {
        const r = rep.get(id);
        if (!r) return '<td class="num cell-na">—</td>';
        if (r.collided) { hits++; return `<td class="num cell-miss">${r.warnedAt !== null ? r.warnedAt.toFixed(1) + ' m, hit' : 'missed'}</td>`; }
        if (r.warnedAt === null) return '<td class="num cell-na">no alert</td>';
        const how = r.how === 'speech' ? ' (spoken)' : '';
        return `<td class="num ${r.warnedAt >= 2.0 ? 'cell-ok' : 'cell-late'}">${r.warnedAt.toFixed(1)} m${how}</td>`;
      }).join('');
      return `<tr class="${k === opts.sensor ? 'current' : ''}"><td>${esc(FS.SENSORS[k].label)}</td>${cellsH}<td class="num ${hits ? 'cell-miss' : 'cell-ok'}">${hits}</td></tr>`;
    }).join('');
    void lux; void target;
  }
  $('bench').onclick = runBench;

  // ------------------------------------------------------------------ spec table
  function renderSpec() {
    const S = FS.SENSORS;
    const rows = [
      ['l5cx', 'Yes, 8×8 zones', 'Sees through', 'Partly (2 of 9 sub-rays)', 'Yes', 'DS13754, 8×8 @ 15 Hz'],
      ['l8cx', 'Yes, 8×8 zones', 'Sees through', 'Partly', 'Yes', 'DS14161, 8×8 @ 15 Hz'],
      ['mb1240', 'No, one distance', 'Yes, head-on', 'Yes (wide-ish beam)', 'No: echo glances off', 'MaxBotix MB1240'],
      ['hcsr04', 'No, one distance', 'Yes, head-on', 'Yes', 'No', 'typical HC-SR04 / RCWL'],
      ['tfmini', 'No, one point', 'Sees through', 'Only if dead ahead', 'Only if dead ahead', 'Benewake TFmini-S'],
      ['camera', 'Bearing only', 'No', 'No class', 'No class', 'YOLO26n on COCO'],
    ];
    $('spec-body').innerHTML = rows.map(([k, dir, glass, pole, door, src]) => {
      const s = S[k];
      const dark = s.kind === 'none' ? '—' : FS.maxRange(s, 0, opts.target).toFixed(2) + ' m';
      const day = s.kind === 'none' ? '—' : FS.maxRange(s, 5000, opts.target).toFixed(2) + ' m';
      return `<tr class="${k === opts.sensor ? 'current' : ''}"><td>${esc(s.label)}</td><td>${dir}</td><td class="num">${dark}</td><td class="num">${day}</td><td>${glass}</td><td>${pole}</td><td>${door}</td><td><span class="badge ${k === 'camera' ? 'b-published' : 'b-datasheet'}">${k === 'camera' ? 'published' : 'datasheet'}</span> ${src}</td></tr>`;
    }).join('');
  }
  document.querySelectorAll('[data-target]').forEach((b) => b.addEventListener('click', renderSpec));
  renderSpec();

  // ------------------------------------------------------------------ architecture step-through
  const NODES = {
    tof: [40, 66, 'ToF sensor', '8×8 · 15 Hz'], i2c: [210, 66, 'I²C read', '64 dist + status'], tilt: [380, 66, 'Tilt correction', 'IMU pitch − 7°'],
    threat: [550, 66, 'Threat per sector', 'hysteresis · TTC'], pwm: [720, 66, 'Motor PWM', 'L / R patterns'], wd: [890, 66, 'Watchdog', '500 ms · standalone'],
    cam: [40, 290, 'Camera', '640×480 · 70°'], slot: [170, 290, 'Latest-frame slot', 'never queues'], yolo: [300, 290, 'YOLO26n', '43 ms laptop'],
    track: [430, 290, 'IoU tracker', 'stable IDs'], geom: [560, 290, 'Geometry', 'bearing · clock'], fuse: [690, 290, 'Fusion', 'box ↔ ToF zones'],
    arb: [820, 290, 'Arbiter', 'P0–P3 · 2 s'], audio: [950, 290, 'Audio', 'earcons · speech'],
  };
  const EDGES = [['tof', 'i2c'], ['i2c', 'tilt'], ['tilt', 'threat'], ['threat', 'pwm'], ['cam', 'slot'], ['slot', 'yolo'], ['yolo', 'track'], ['track', 'geom'], ['geom', 'fuse'], ['fuse', 'arb'], ['arb', 'audio']];
  const NW = 118, NH = 54;
  function archSvg() {
    let s = `<svg viewBox="0 0 1100 400" role="img" aria-label="Two-loop architecture diagram"><defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#6b7c92"/></marker></defs>`;
    s += `<rect class="lane" x="20" y="22" width="1060" height="122" rx="10"/><text class="lanelab" x="34" y="44">HEAD UNIT · RP2350 SAFETY LOOP · C, NO OS</text>`;
    s += `<rect class="lane" x="20" y="246" width="1060" height="122" rx="10"/><text class="lanelab" x="34" y="268">POCKET UNIT · HOST PERCEPTION LOOP · PYTHON</text>`;
    for (const [a, b] of EDGES) { const A = NODES[a], B = NODES[b]; s += `<path class="edge" data-e="${a}-${b}" d="M${A[0] + NW},${A[1] + NH / 2} L${B[0] - 2},${B[1] + NH / 2}"/>`; }
    // USB link: RANGE/SAFETY up to fusion, HAPTIC_CMD down to motors
    s += `<path class="edge" data-e="link-up" d="M${NODES.threat[0] + NW / 2},${NODES.threat[1] + NH} C ${NODES.threat[0] + 60},200 ${NODES.fuse[0] + 40},210 ${NODES.fuse[0] + NW / 2},${NODES.fuse[1] - 2}"/>`;
    s += `<path class="edge" data-e="link-down" d="M${NODES.arb[0] + NW / 2},${NODES.arb[1]} C ${NODES.arb[0] + 50},200 ${NODES.pwm[0] + 80},190 ${NODES.pwm[0] + NW / 2 + 20},${NODES.pwm[1] + NH + 2}"/>`;
    s += `<text class="lanelab" x="600" y="196">USB CDC · COBS + CRC-16</text><text class="lanelab" x="600" y="212" style="font-weight:400">RANGE · SAFETY · HEARTBEAT ↓ host   HOST_HB · HAPTIC_CMD ↑ MCU</text>`;
    for (const [k, [x, y, t, sub]] of Object.entries(NODES)) s += `<g class="node" data-n="${k}"><rect x="${x}" y="${y}" width="${NW}" height="${NH}" rx="8"/><text x="${x + 10}" y="${y + 22}">${t}</text><text class="s" x="${x + 10}" y="${y + 40}">${sub}</text></g>`;
    return s + '</svg>';
  }
  $('arch').innerHTML = archSvg();
  const STEPS = [
    ['Safety loop · 1', 'A ToF frame is ready', ['tof'], [], 'Every 67 ms (8×8 at 15 Hz [datasheet]) the sensor finishes a frame of 64 distances. The firmware polls data-ready over I²C, or uses the INT pin, where the interrupt handler only sets a flag. Nothing slow ever runs in an interrupt.'],
    ['Safety loop · 2', 'Read it over I²C', ['i2c'], ['tof-i2c'], '64 distances and 64 status bytes per frame. At 400 kHz to 1 MHz this takes roughly 5–25 ms [estimate: measure it with a logic analyzer]. The sensor\'s ~84 KB firmware is uploaded once at boot, which takes about 1.9 s at 400 kHz [computed].'],
    ['Safety loop · 3', 'Tilt correction drops the floor', ['tilt'], ['i2c-tilt'], 'A complementary filter on the IMU gives head pitch. Each zone\'s ray is rotated by pitch minus the 7° mount tilt. Returns within 15 % of where the floor should be are dropped (G), and so are returns more than 30 cm above the head (^). Without this, looking at the floor would buzz.'],
    ['Safety loop · 4', 'One threat level per sector', ['threat'], ['tilt-threat'], 'Columns 0–2, 3–4 and 5–7 become left, centre and right; each keeps its nearest valid distance. Levels switch at 2.3 / 1.6 / 1.0 m, with 150 mm hysteresis. A Theil–Sen closing speed over the last 8 frames raises a level when time to contact is under 1.5 s. Anything under 0.5 m dead ahead is always HIGH, and the host cannot change that.'],
    ['Safety loop · 5', 'Motors', ['pwm'], ['threat-pwm'], 'The side motor buzzes for a side sector, both buzz for the centre. Slow pulse, fast pulse, continuous: like a parking sensor. End to end that is about 100–140 ms [estimate] against a 150 ms target, and none of it depends on the pocket computer.'],
    ['Link', 'USB link and heartbeats', ['wd'], ['link-up', 'link-down'], 'RANGE and SAFETY frames go up at 15 Hz (~3 kB/s [computed]) with a HEARTBEAT at 10 Hz. The host answers with HOST_HB. If no host heartbeat arrives for 500 ms, the MCU switches to STANDALONE and keeps protecting the user. A hung MCU is reset by its own 500 ms watchdog.'],
    ['Perception loop · 1', 'Camera → YOLO26n, latest frame wins', ['cam', 'slot', 'yolo'], ['cam-slot', 'slot-yolo'], 'Frames that arrive while the detector is busy are dropped, never queued, so latency cannot pile up. YOLO26n takes 43 ms (p50) at 640 px on the laptop CPU [measured] and 67 ms on a Pi 5 with NCNN [published]. It is NMS-free: the network outputs final boxes.'],
    ['Perception loop · 2', 'Tracker and geometry', ['track', 'geom'], ['yolo-track', 'track-geom'], 'An IoU tracker gives each object a stable ID, so a chair is announced once, not 15 times a second. Bearing = atan((u − cx) / fx). 0° is 12 o\'clock and each hour is 30°. Without a range sensor, distance comes from box height: a 1.7 m person 300 px tall is about 2.6 m away [computed].'],
    ['Perception loop · 3', 'Fusion with the range grid', ['fuse'], ['geom-fuse', 'link-up'], 'Each box is mapped onto the ToF zones it overlaps, and the 30th-percentile distance is taken, because the object is the nearest thing in its box. ToF obstacles that no box explains become unknown obstacles, and they are still hazards.'],
    ['Perception loop · 4', 'The arbiter decides what to say', ['arb', 'audio'], ['fuse-arb', 'arb-audio', 'link-down'], 'P0, imminent: a haptic command to the MCU, which also stops any speech. P1: one panned earcon stream. P2: announce a new person once, at least 2 s between messages. P3: the button answer. It never says "clear": with nothing to report, it plays a neutral tone.'],
  ];
  let step = 0;
  function showStep(i) {
    step = (i + STEPS.length) % STEPS.length;
    const [k, h, nodes, edges, p] = STEPS[step];
    $('step-k').textContent = `${k} · step ${step + 1} of ${STEPS.length}`;
    $('step-h').textContent = h; $('step-p').textContent = p;
    document.querySelectorAll('#arch .node').forEach((n) => n.classList.toggle('hot', nodes.includes(n.dataset.n)));
    document.querySelectorAll('#arch .edge').forEach((e) => e.classList.toggle('hot', edges.includes(e.dataset.e)));
  }
  $('step-next').onclick = () => showStep(step + 1);
  $('step-prev').onclick = () => showStep(step - 1);
  showStep(0);

  // latency budgets (ms)
  const BUDGETS = [
    { name: 'Safety path', limit: 150, total: '≈100–140 ms', label: 'estimate', segs: [[67, '#a08bff', 'frame wait ≤ 67'], [15, '#46c2e8', 'I²C 5–25'], [2, '#e6ebf2', 'logic'], [35, '#ff4f5e', 'motor spin-up 20–50']] },
    { name: 'Vision path, laptop', limit: 400, total: '43 ms inference', label: 'measured', segs: [[33, '#2f3e52', 'frame wait'], [43, '#4fd1a5', 'YOLO26n 43'], [1, '#e6ebf2', 'track + fuse + arbiter'], [40, '#5d6a7c', 'audio start (to measure)']] },
    { name: 'Vision path, Pi 5 NCNN', limit: 400, total: '67 ms inference', label: 'published', segs: [[33, '#2f3e52', 'frame wait'], [67, '#b4b8ff', 'YOLO26n 67'], [2, '#e6ebf2', 'track + fuse + arbiter'], [40, '#5d6a7c', 'audio start (to measure)']] },
  ];
  const SCALE = 450;
  $('budget').innerHTML = BUDGETS.map((b) => `<div class="bar"><span>${b.name}</span><div class="track" title="${b.segs.map((s) => s[2]).join(' · ')}">${b.segs.map((s) => `<span style="width:${(s[0] / SCALE) * 100}%;background:${s[1]}" title="${s[2]}"></span>`).join('')}<i class="lim" style="left:${(b.limit / SCALE) * 100}%"></i></div><span class="mono" style="font-size:0.78rem">${b.total} <span class="badge b-${b.label === 'estimate' ? 'estimate' : b.label}">${b.label}</span></span></div>`).join('') +
    '<p class="hint">White ticks mark the targets: 150 ms for the safety path (N1) and 400 ms p95 for the vision path (N2). Scale 0–450 ms. Audio-device start-up is not measured yet.</p>';

  // ------------------------------------------------------------------ protocol inspector
  function renderProtocol() {
    const f = sys.mcu.lastFrames[FS.MSG.SAFETY];
    if (!f) return;
    const raw = f.raw;
    const cls = (i) => (i === 0 ? 'f-type' : i === 1 ? 'f-seq' : i < 6 ? 'f-t' : i < 9 ? 'f-thr' : i < 15 ? 'f-mm' : 'f-crc');
    $('raw-bytes').innerHTML = raw.map((b, i) => `<span class="${cls(i)}">${b.toString(16).padStart(2, '0')}</span>`).join('');
    // mark COBS code bytes by walking the encoding
    const enc = f.enc, codes = new Set();
    for (let i = 0; i < enc.length - 1;) { codes.add(i); i += enc[i] || 1; }
    $('enc-bytes').innerHTML = enc.map((b, i) => `<span class="${i === enc.length - 1 ? 'f-del' : codes.has(i) ? 'f-code' : ''}">${b.toString(16).padStart(2, '0')}</span>`).join('');
    const thr = raw.slice(6, 9).join(' / ');
    const crcOk = FS.crc16([...'123456789'].map((c) => c.charCodeAt(0))) === 0x29b1;
    $('proto-stats').textContent = `seq ${raw[1]} · threat L/C/R ${thr} · ${raw.length} bytes raw → ${enc.length} on the wire (purple outline = COBS code bytes, last byte = 0x00 delimiter). Link so far: ${sys.linkStats.frames} frames, ${sys.linkStats.bad} bad, ${sys.linkStats.gaps} lost. CRC check value crc16("123456789") = 0x29B1: ${crcOk ? 'verified in your browser' : 'FAILED'}.`;
  }

  // ------------------------------------------------------------------ hardware view
  const PARTS = [
    ['tof', 'VL53L5CX / VL53L8CX 8×8 ToF', 'On the bridge, tilted ~7° down. 45° × 45° field of view, 64 zones, 15 Hz. Behind a clean, flush cover window.'],
    ['cam', 'USB UVC camera', 'About 70° horizontal field of view. USB, not the Pi\'s ribbon cable, because a metre-long ribbon to a pocket is not reliable.'],
    ['imu', 'LSM6DSOX IMU', 'Accelerometer + gyro, complementary filter for head pitch. Chosen over the BNO085, whose I²C clock stretching is unreliable on RP2xxx.'],
    ['motorL', 'Vibration motors', 'Coin ERMs on both temples, through MOSFET driver boards with flyback diodes. Touch is fast and private and leaves the ears free.'],
    ['pico', 'Raspberry Pi Pico 2 (RP2350)', 'The safety MCU: C, timer-driven super-loop, hardware watchdog. Opposite the camera for balance.'],
    ['bone', 'Wired bone-conduction audio', 'Leaves the ear canal open for traffic sounds. Wired, because Bluetooth adds delay.'],
    ['cable', 'One USB cable', 'Carries the MCU link and the camera to the pocket unit, with strain relief behind the ear.'],
    ['pi', 'Raspberry Pi 5 + active cooler', 'Runs perception. Without a 5 V / 5 A supply its USB ports are limited to 600 mA total [RPi white paper].'],
    ['bank', 'USB-C power bank', '10,000 mAh ≈ 31 Wh usable: about 3–4 h at 7.5–10 W [computed from estimates].'],
  ];
  $('parts').innerHTML = PARTS.map(([k, t, d]) => `<button data-p="${k}"><b>${t}</b><span>${d}</span></button>`).join('');
  $('plabels').innerHTML = [['tof', 'ToF 8×8'], ['cam', 'Camera'], ['imu', 'IMU'], ['motorL', 'Motor L'], ['motorR', 'Motor R'], ['pico', 'Pico 2'], ['bone', 'Bone conduction'], ['cable', 'USB cable'], ['pi', 'Pi 5'], ['bank', 'Power bank']].map(([k, t]) => `<div data-part="${k}">${t}</div>`).join('');
  let product = null, productVisible = false, highlight = null;
  try { if (window.THREE) product = new window.FSScene.ProductView($('product'), $('plabels')); } catch (e) { console.error(e); }
  $('explode').oninput = (e) => { if (product) product.explode = +e.target.value / 100; };
  document.querySelectorAll('#parts button').forEach((b) => {
    b.onmouseenter = b.onfocus = () => { highlight = b.dataset.p; document.querySelectorAll('#parts button').forEach((x) => x.classList.toggle('active', x === b)); };
    b.onclick = () => { highlight = b.dataset.p; };
  });
  if ('IntersectionObserver' in window) new IntersectionObserver((es) => { productVisible = es.some((e) => e.isIntersecting); }).observe($('product'));
  else productVisible = true;

  // ------------------------------------------------------------------ numbers
  const NUMBERS = [
    ['YOLO26n inference, 640 px, laptop CPU (i7-11370H)', '43.1 ms p50 · 48.3 ms p95', 'measured', '2026-12-01, PyTorch CPU, 60 frames'],
    ['YOLO26n inference, 320 px, laptop CPU', '22.2 ms p50 · 25.2 ms p95', 'measured', '2026-12-01'],
    ['YOLO26n on a Raspberry Pi 5, 640 px', '67 ms NCNN · 299 ms PyTorch', 'published', 'Ultralytics Raspberry Pi guide'],
    ['VL53L5CX 8×8 @ 15 Hz max range, white / 17 % grey', 'dark 3.5 / 1.3 m · 5 klux 1.1 / 0.8 m', 'datasheet', 'DS13754, inner zones'],
    ['VL53L8CX 8×8 @ 15 Hz max range, white / 17 % grey', 'dark 4.0 / 2.45 m · 5 klux 1.55 / 1.15 m', 'datasheet', 'DS14161'],
    ['ToF range in direct sun (~100 klux)', 'L5CX ~0.3 m · L8CX ~0.6 m', 'extrap', 'No published figure: extrapolated for this demo'],
    ['TFmini-S LiDAR', '0.1–12 m (7 m on 10 %) · 2° beam · rated to 70 klux', 'datasheet', 'Benewake'],
    ['MaxBotix MB1240 ultrasonic', '0.2–7.65 m · 10 Hz', 'datasheet', 'Sees glass head-on; sunlight-immune'],
    ['Warning distance', '2.3 m', 'computed', '1.0 s reaction + 0.3 s latency at 1.4 m/s + 0.5 m margin'],
    ['Safety-path latency', '≈100–140 ms (target ≤ 150)', 'estimate', 'Measure with a logic analyzer + slow-motion video'],
    ['Spoken phrase "person, 1 o\'clock, 2 metres"', '1.61 s', 'measured', 'Windows SAPI clips, silence trimmed: fits the 2 s spacing'],
    ['C firmware vs Python safety logic', '190 / 190 frames identical', 'tested', 'Shared vectors, -Wall -Werror, ASan/UBSan'],
    ['This page\'s JavaScript port vs the same vectors', '190 / 190 frames identical', 'tested', 'Checked with Node before publishing'],
    ['Everything in the walk-through and run report', 'simulated', 'sim', 'World, sensors and detections are modelled; the decision logic is the real one'],
  ];
  const BADGE = { measured: 'b-measured', published: 'b-published', datasheet: 'b-datasheet', computed: 'b-computed', estimate: 'b-estimate', extrap: 'b-extrap', tested: 'b-tested', sim: 'b-sim' };
  const BADGE_TXT = { extrap: 'extrapolated', sim: 'simulated' };
  $('numbers-body').innerHTML = NUMBERS.map(([f, v, l, n]) => `<tr><td>${esc(f)}</td><td class="num">${esc(v)}</td><td><span class="badge ${BADGE[l]}">${BADGE_TXT[l] || l}</span></td><td>${esc(n)}</td></tr>`).join('');

  // ------------------------------------------------------------------ main loop
  let last = performance.now(), panelT = 0, protoT = 0, productLast = performance.now();
  function frame(now) {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    if (playing) sys.step(dt * speed);
    handleCues();
    if (stage) {
      try {
        stage.resize();
        stage.update(sys, sys.mcu.motors || [false, false], sys.lux());
        stage.render();
      } catch (e) { console.error(e); stage = null; }
    }
    drawPip();
    if (now - panelT > 66) { panelT = now; updatePanels(); updateHud(); renderReport(false); }
    if (now - protoT > 250) { protoT = now; renderProtocol(); }
    if (sys.walker.done && $('done').hidden && sys.walker.speed < 0.05) {
      const reps = [...sys.report.values()];
      const hits = reps.filter((r) => r.collided).length, warned = reps.filter((r) => r.warnedAt !== null).length;
      $('done-text').textContent = `${warned} of ${reps.length} obstacles produced an alert, ${hits} collision${hits === 1 ? '' : 's'} with ${sys.sensor.short}. Try another sensor or more sunlight, or compare them all in "Which sensor?".`;
      $('done').hidden = false;
    }
    if (product && productVisible) { const pd = Math.min(0.05, (now - productLast) / 1000); product.frame_(pd, highlight); }
    productLast = now;
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  // run the benchmark once in the background so the comparison table is filled on arrival
  setTimeout(runBench, 2500);
})();
