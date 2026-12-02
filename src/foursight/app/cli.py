"""Command line: foursight {run, sim, replay, report, calibrate, bench, vocab}."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from foursight.config import AppConfig, load_config

DEFAULT_CONFIG = Path("config/default.yaml")


def _overrides(pairs: list[str]) -> dict[str, object]:
    out: dict[str, object] = {}
    for pair in pairs:
        key, _, raw = pair.partition("=")
        out[key] = yaml.safe_load(raw)  # "true" -> True, "2.5" -> 2.5, "COM7" -> "COM7"
    return out


def _cfg(args: argparse.Namespace, extra: dict[str, object] | None = None) -> AppConfig:
    path = args.config if args.config and args.config.exists() else None
    return load_config(path, {**(extra or {}), **_overrides(args.set)})


def cmd_run(args: argparse.Namespace) -> int:
    from foursight.app.runtime import LiveApp

    cfg = _cfg(args)
    path = LiveApp(cfg, show=not args.no_show, duration_s=args.duration).run()
    if path:
        print(f"session log: {path}\nnext: uv run foursight report {path}")
    return 0


def _parse_events(spec: str) -> tuple[object, ...]:
    from foursight.app.simrun import SimEvent

    events = []
    for item in filter(None, spec.split(",")):
        t, _, what = item.partition(":")
        events.append(SimEvent(float(t), what.strip()))
    return tuple(events)


def cmd_sim(args: argparse.Namespace) -> int:
    sim_cfg = {
        "camera.source": "sim",
        "detector.kind": "oracle",
        "mcu.kind": "sim",
        "mcu.scenario": args.scenario,
    }
    if args.headless:
        from foursight.app.recorder import Recorder
        from foursight.app.report import build_report
        from foursight.app.simrun import SimEvent, run_sim

        cfg = _cfg(args, {**sim_cfg, "audio.kind": "console"})
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = cfg.record.dir / f"sim-{args.scenario}-{stamp}.jsonl"
        rec = Recorder(path)
        events = tuple(e for e in _parse_events(args.events) if isinstance(e, SimEvent))
        res = run_sim(cfg, args.scenario, args.duration, events=events, recorder=rec)
        rec.close()
        print(f"[SIMULATED] scenario={args.scenario} duration={args.duration}s")
        for t, cue in res.cues:
            print(f"  {t:6.2f}s  P{cue.priority} {cue.kind:<11} {cue.text}")
        print(f"link: {res.link_frames} frames, {res.link_bad} bad, {res.link_gaps} seq gaps")
        print()
        print(build_report(path))
        print(f"log: {path}")
        return 0
    from foursight.app.runtime import LiveApp

    cfg = _cfg(args, sim_cfg)
    LiveApp(cfg, show=True, duration_s=args.duration if args.duration > 0 else None).run()
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from foursight.app.recorder import replay

    res = replay(args.log)
    print(f"ticks: {res.ticks}, cues recorded: {res.cues_recorded}, replayed: {res.cues_replayed}")
    if res.deterministic:
        print("DETERMINISTIC: every tick produced identical cues")
        return 0
    print(f"MISMATCH on {len(res.mismatches)} ticks; first at t={res.mismatches[0][0]:.3f}")
    print("  recorded:", res.mismatches[0][1])
    print("  replayed:", res.mismatches[0][2])
    return 1


def cmd_report(args: argparse.Namespace) -> int:
    from foursight.app.report import build_report

    text = build_report(args.log)
    print(text)
    if args.append:
        with args.append.open("a", encoding="utf-8") as fh:
            fh.write(f"\n<!-- added {datetime.now():%Y-%m-%d %H:%M} -->\n{text}")
        print(f"appended to {args.append}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from foursight.perception.calibrate import calibrate_interactive

    intr = calibrate_interactive(args.out, args.index, args.cols, args.rows, args.square_mm)
    return 0 if intr else 1


def cmd_bench(args: argparse.Namespace) -> int:
    """Time the detector alone: the number for MEASUREMENTS.md. Frames are never saved."""
    import platform

    import cv2
    import numpy as np

    from foursight.devices.camera import CameraFrame
    from foursight.perception.detector import UltralyticsDetector

    cfg = _cfg(args)
    det = UltralyticsDetector(cfg.detector.weights, args.imgsz, cfg.detector.conf, args.device)
    cap = None
    still = None
    if args.image is not None:
        still = cv2.imread(str(args.image))
        if still is None:
            print(f"cannot read {args.image}")
            return 1
    else:
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(cfg.camera.index, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.height)
    times: list[float] = []
    last: list[str] = []
    try:
        for i in range(args.warmup + args.frames):
            if still is not None:
                img = still
            else:
                assert cap is not None
                ok, img = cap.read()
                if not ok:
                    print("camera read failed")
                    return 1
            t0 = time.perf_counter()
            dets = det.detect(CameraFrame(i, 0.0, img.astype(np.uint8)))
            if i >= args.warmup:
                times.append((time.perf_counter() - t0) * 1000)
            last = [f"{d.cls} {d.conf:.2f}" for d in dets]
    finally:
        if cap is not None:
            cap.release()
    q = statistics.quantiles(times, n=20)
    src = f"image {args.image}" if args.image else f"camera {cfg.camera.index}"
    print(
        f"[measured {datetime.now():%Y-%m-%d}] {det.name} device={args.device} "
        f"cpu={platform.processor() or platform.machine()} source={src}"
    )
    print(
        f"frames={len(times)} p50={statistics.median(times):.1f} ms p95={q[18]:.1f} ms "
        f"min={min(times):.1f} max={max(times):.1f}"
    )
    print("last frame detections:", ", ".join(last) or "none")
    return 0


def cmd_vocab(args: argparse.Namespace) -> int:
    from foursight.decide.cues import VOCABULARY

    for cid, text in sorted(VOCABULARY.items()):
        print(f"{cid}\t{text}")
    return 0


def cmd_rangetest(args: argparse.Namespace) -> int:
    """Distance test against a taped distance. Saves numbers only, unless --save-frames."""
    from foursight.app.rangetest import append_rows, measure, read_rows, run_summary, summarise

    if args.report:
        if not args.out.exists():
            print(f"no runs yet in {args.out}")
            return 1
        print(summarise(read_rows(args.out)), end="")
        return 0
    if args.distance is None or args.distance <= 0:
        print("give the taped distance: --distance 1.0 (metres, lens to chest)")
        return 2
    cfg = _cfg(args)
    print(f"measuring for {args.seconds:g} s at {args.distance:g} m: face the camera, keep still")
    rows, frames = measure(
        cfg, args.distance, args.seconds, args.label, args.save_frames, with_moge=args.moge
    )
    append_rows(args.out, rows)
    print(run_summary(rows, frames, args.distance))
    print(f"appended {len(rows)} rows to {args.out}; compare: uv run foursight rangetest --report")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="foursight", description="4Sight v2 host software")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set detector.imgsz=320",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="live: camera + detector + MCU (sim or serial) + audio")
    r.add_argument("--no-show", action="store_true")
    r.add_argument("--duration", type=float, default=None)
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("sim", help="simulated world, virtual MCU, synthetic camera")
    s.add_argument("--scenario", default="hallway")
    s.add_argument("--duration", type=float, default=0.0)
    s.add_argument("--headless", action="store_true", help="virtual time, no window")
    s.add_argument("--events", default="", help='e.g. "2.0:press_a,4:host_crash,5:host_back"')
    s.set_defaults(func=cmd_sim)

    rp = sub.add_parser("replay", help="re-run a session log and check determinism")
    rp.add_argument("log", type=Path)
    rp.set_defaults(func=cmd_replay)

    rep = sub.add_parser("report", help="latency and cue metrics from a session log")
    rep.add_argument("log", type=Path)
    rep.add_argument("--append", type=Path, default=None, help="append to MEASUREMENTS.md")
    rep.set_defaults(func=cmd_report)

    c = sub.add_parser("calibrate", help="checkerboard camera calibration")
    c.add_argument("--out", type=Path, default=Path("config/camera.yaml"))
    c.add_argument("--index", type=int, default=0)
    c.add_argument("--cols", type=int, default=9)
    c.add_argument("--rows", type=int, default=6)
    c.add_argument("--square-mm", type=float, default=25.0)
    c.set_defaults(func=cmd_calibrate)

    b = sub.add_parser("bench", help="time the detector on webcam frames")
    b.add_argument("--frames", type=int, default=100)
    b.add_argument("--warmup", type=int, default=10)
    b.add_argument("--imgsz", type=int, default=640)
    b.add_argument("--device", default="cpu")
    b.add_argument("--image", type=Path, default=None, help="time on a still image, no camera")
    b.set_defaults(func=cmd_bench)

    rt = sub.add_parser("rangetest", help="distance test: every range method vs a taped distance")
    rt.add_argument(
        "--distance", type=float, help="true distance in m, camera lens to the person's chest"
    )
    rt.add_argument("--seconds", type=float, default=10.0)
    rt.add_argument("--label", default="", help='e.g. "standing, lamp light"')
    rt.add_argument("--out", type=Path, default=Path("runs/rangetest.csv"))
    rt.add_argument(
        "--save-frames", type=int, default=0, help="keep this many frames, faces blurred"
    )
    rt.add_argument("--report", action="store_true", help="compare all runs in --out")
    rt.add_argument(
        "--moge", action="store_true", help="also run MoGe-2 (slow: use --seconds 30 or more)"
    )
    rt.set_defaults(func=cmd_rangetest)

    v = sub.add_parser("vocab", help="list the pre-rendered speech vocabulary")
    v.set_defaults(func=cmd_vocab)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
