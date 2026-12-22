"""Helpers to build the demo ground truth (data/behavior/gt/): candidates, check sheets, contact sheets.

    python scripts/build_demo_gt.py candidates     # -> gt/candidates.json
    python scripts/build_demo_gt.py sheets         # -> gt/sheets/<room>/<id>.png
    python scripts/build_demo_gt.py contact --room classroom-01 [--step 5]
    python scripts/build_demo_gt.py crop --room classroom-01 --seat 04 --t 10 --t 12 ...   # ad-hoc crops
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data" / "behavior" / "gt"
ROOMS = ["classroom-01", "classroom-02", "classroom-03"]
VIDEO = {r: ROOT / "demo_video" / f"{r}.mp4" for r in ROOMS}
_META = {}


def family(title: str) -> str:
    return "DWELL" if title == "MULTI_PERSON_DWELL_NEAR_SEAT" else "NEIGHBOR"


def seat_no(code: str) -> str:
    return code.split("-")[-1]


def load_incidents(path: Path, room: str):
    out = []
    if not path.exists():
        return out
    for e in json.loads(path.read_text(encoding="utf-8")):
        s = float(e["behavior_start_ms"]) / 1000
        t = max(float(e["first_seen_ms"]), float(e["last_seen_ms"])) / 1000
        out.append({"room": room, "seat_code": e["seat_code"], "start_s": s, "end_s": max(t, s),
                    "title": e["title"], "focus": (e.get("metadata") or {}).get("focus")})
    return out


def meta(room):
    if room not in _META:
        _META[room] = json.loads((ROOT / "data/behavior/real" / f"{room}_meta.json").read_text())
    return _META[room]


def build_candidates():
    reviews = json.loads((ROOT / "data/behavior/real/reviews.json").read_text())
    cands = []
    for room in ROOMS:
        items = [dict(i, src="current") for i in load_incidents(GT / f"run_{room}" / "events.json", room)]
        items += [dict(i, src="demo_final") for i in load_incidents(ROOT / "data/demo_final" / room / "events.json", room)]
        items.sort(key=lambda i: (i["seat_code"], i["start_s"]))
        merged = []
        for it in items:
            for m in merged:
                if (m["seat_code"] == it["seat_code"] and family(m["title"]) == family(it["title"])
                        and it["start_s"] <= m["end_s"] + 2.0 and it["end_s"] >= m["start_s"] - 2.0):
                    m["start_s"] = min(m["start_s"], it["start_s"])
                    m["end_s"] = max(m["end_s"], it["end_s"])
                    m["sources"].add(it["src"])
                    m["titles"].add(it["title"])
                    m["focus"] = m["focus"] or it["focus"]
                    break
            else:
                merged.append({"room": room, "seat_code": it["seat_code"], "start_s": it["start_s"], "end_s": it["end_s"],
                               "title": it["title"], "titles": {it["title"]}, "sources": {it["src"]},
                               "focus": it["focus"], "reviews": []})
        for r in [r for r in reviews if r["room_code"].lower() == room]:
            fam = family(r["behavior"])
            pool = [m for m in merged if m["seat_code"] == r["seat_code"] and family(m["title"]) == fam]
            if r["start_s"] is not None:
                p2 = [m for m in pool if r["start_s"] <= m["end_s"] + 2 and (r["end_s"] or r["start_s"]) >= m["start_s"] - 2]
                pool = p2 or pool
                if not pool:
                    merged.append({"room": room, "seat_code": r["seat_code"], "start_s": r["start_s"],
                                   "end_s": r["end_s"] or r["start_s"], "title": r["behavior"],
                                   "titles": {r["behavior"]}, "sources": {"review"}, "focus": None, "reviews": []})
                    pool = [merged[-1]]
                pool[0]["reviews"].append(r["decision"])
            elif pool:
                for m in pool:  # untimed: attach to every incident of that seat/family
                    m["reviews"].append(r["decision"])
            else:
                print("unmatched review", room, r["seat_code"], r["behavior"], r["decision"])
        merged.sort(key=lambda m: (m["start_s"], m["seat_code"]))
        for k, m in enumerate(merged, 1):
            m["id"] = f"{room[-2:]}_{k:02d}_s{seat_no(m['seat_code'])}"
            m["sources"] = sorted(m["sources"])
            m["titles"] = sorted(m["titles"])
            m["review_counts"] = {d: m["reviews"].count(d) for d in sorted(set(m["reviews"]))}
            cands.append(m)
    (GT / "candidates.json").write_text(json.dumps(cands, indent=1))
    for c in cands:
        print(c["id"], round(c["start_s"], 1), round(c["end_s"], 1), c["title"][:22], c["sources"], c["review_counts"])


def seat_box(room, seat_code, focus, W=1920, H=1080, pad_x=0.9, pad_y=0.6):
    poly = np.array(meta(room)["polygons"][seat_code], dtype=float)
    pts = poly
    if focus and focus.get("person_bbox"):
        b = focus["person_bbox"]
        pts = np.vstack([poly, [[b[0], b[1]], [b[2], b[3]]]])
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    w2 = max(w * (1 + 2 * pad_x), 440)
    h2 = max(h * (1 + 2 * pad_y), 330)
    if w2 / h2 > 4 / 3:
        h2 = w2 * 3 / 4
    else:
        w2 = h2 * 4 / 3
    w2, h2 = min(w2, W), min(h2, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0 = int(np.clip(cx - w2 / 2, 0, W - w2))
    Y0 = int(np.clip(cy - h2 / 2, 0, H - h2))
    return X0, Y0, int(w2), int(h2), poly


def read_frame(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    return f if ok else None


def put(img, text, org, scale=0.6, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def tile(cap, room, seat_code, focus, t, label, size=(480, 360), box=None):
    f = read_frame(cap, t)
    X, Y, w, h, poly = box or seat_box(room, seat_code, focus)
    if f is None:
        return np.zeros((size[1], size[0], 3), np.uint8)
    c = f[Y:Y + h, X:X + w].copy()
    cv2.polylines(c, [np.round(poly - [X, Y]).astype(np.int32)], True, (0, 255, 255), 2)
    c = cv2.resize(c, size)
    put(c, f"{label} t={t:.1f}s", (6, 20), 0.55)
    return c


def sheets():
    cands = json.loads((GT / "candidates.json").read_text())
    caps = {r: cv2.VideoCapture(str(VIDEO[r])) for r in ROOMS}
    for c in cands:
        d = GT / "sheets" / c["room"]
        d.mkdir(parents=True, exist_ok=True)
        ts = np.linspace(max(0, c["start_s"] - 1), c["end_s"] + 1, 6)
        box = seat_box(c["room"], c["seat_code"], c["focus"])
        tiles = [tile(caps[c["room"]], c["room"], c["seat_code"], c["focus"], t, f"{k + 1}", box=box) for k, t in enumerate(ts)]
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        head = np.zeros((50, grid.shape[1], 3), np.uint8)
        put(head, f"{c['id']} {c['seat_code'][-9:]} [{c['start_s']:.1f}-{c['end_s']:.1f}s] {','.join(c['titles'])}", (6, 20), 0.55)
        put(head, f"src={','.join(c['sources'])} proctor={c['review_counts']}", (6, 42), 0.55)
        cv2.imwrite(str(d / f"{c['id']}.png"), np.vstack([head, grid]))
    print("sheets done", len(cands))


def contact(room, step=5.0, t0=0.0, t1=None):
    cap = cv2.VideoCapture(str(VIDEO[room]))
    t1 = t1 or cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    d = GT / "contact" / room
    d.mkdir(parents=True, exist_ok=True)
    times = np.arange(t0, t1, step)
    per = 6
    for c in meta(room)["seat_codes"]:
        box = seat_box(room, c, None, pad_x=0.9, pad_y=0.7)
        rows = []
        for i in range(0, len(times), per):
            row = [tile(cap, room, c, None, t, "", size=(320, 240), box=box) for t in times[i:i + per]]
            while len(row) < per:
                row.append(np.zeros_like(row[0]))
            rows.append(np.hstack(row))
        img = np.vstack(rows)
        head = np.zeros((30, img.shape[1], 3), np.uint8)
        put(head, f"{room} {c[-2:]} t={times[0]:.0f}..{times[-1]:.0f}s step {step:g}s", (6, 22), 0.6)
        cv2.imwrite(str(d / f"{seat_no(c)}_{int(t0)}.jpg"), np.vstack([head, img]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("contact done", room)


def crop(room, seat, ts, pad=0.45, size=(640, 480)):
    cap = cv2.VideoCapture(str(VIDEO[room]))
    code = [c for c in meta(room)["seat_codes"] if seat_no(c) == seat][0]
    box = seat_box(room, code, None, pad_x=pad, pad_y=pad)
    tiles = [tile(cap, room, code, None, t, "", size=size, box=box) for t in ts]
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    img = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    p = GT / "adhoc"
    p.mkdir(exist_ok=True)
    out = p / f"{room[-2:]}_{seat}_{int(ts[0])}.jpg"
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(out)


def grid(room, step=5.0, t0=2.5, cols=7):
    """One image per time: every seat's crop, labelled with the seat number (for scanning missed behaviour)."""
    cap = cv2.VideoCapture(str(VIDEO[room]))
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    d = GT / "grid" / room
    d.mkdir(parents=True, exist_ok=True)
    codes = meta(room)["seat_codes"]
    boxes = {c: seat_box(room, c, None, pad_x=0.5, pad_y=0.4) for c in codes}
    for t in np.arange(t0, dur - 0.5, step):
        f = read_frame(cap, t)
        tiles = []
        for c in codes:
            X, Y, w, h, poly = boxes[c]
            im = cv2.resize(f[Y:Y + h, X:X + w], (260, 195))
            put(im, seat_no(c), (6, 22), 0.7, (0, 255, 255))
            tiles.append(im)
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        img = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(str(d / f"t{int(t):02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    print("grid done", room)


def finalize():
    """candidates.json + judgements.json -> demo_gt.json and a summary table."""
    cands = json.loads((GT / "candidates.json").read_text())
    j = json.loads((GT / "judgements.json").read_text())
    out = []
    for c in cands:
        label, reason, win = j["candidates"][c["id"]]
        s, e = (win if win else (c["start_s"], c["end_s"]))
        rc = c["review_counts"]
        dec = ("CONFIRMED" if rc.get("CONFIRMED", 0) > rc.get("REJECTED", 0) else
               "REJECTED" if rc.get("REJECTED", 0) > rc.get("CONFIRMED", 0) else
               ("TIE" if rc.get("CONFIRMED", 0) else ("INCONCLUSIVE" if rc else None)))
        out.append({"id": c["id"], "room": c["room"], "seat_code": c["seat_code"], "start_s": round(s, 2), "end_s": round(e, 2),
                    "label": label, "behaviour": ",".join(c["titles"]), "reason": reason, "source": c["sources"],
                    "review_decision": dec, "review_counts": rc, "from_pipeline": True})
    for k, m in enumerate(j["missed"], 1):
        room = m["room"]
        code = [x for x in meta(room)["seat_codes"] if seat_no(x) == m["seat"]][0]
        out.append({"id": f"{room[-2:]}_m{k:02d}_s{m['seat']}", "room": room, "seat_code": code, "start_s": m["start_s"], "end_s": m["end_s"],
                    "label": m["label"], "behaviour": m["behaviour"], "reason": m["reason"], "source": ["visual_scan"],
                    "review_decision": None, "review_counts": {}, "from_pipeline": False})
    (GT / "demo_gt.json").write_text(json.dumps(out, indent=1))
    print("wrote", len(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--room")
    ap.add_argument("--step", type=float, default=5)
    ap.add_argument("--seat")
    ap.add_argument("--t", type=float, action="append")
    ap.add_argument("--t0", type=float, default=0)
    ap.add_argument("--t1", type=float)
    a = ap.parse_args()
    if a.cmd == "candidates":
        build_candidates()
    elif a.cmd == "sheets":
        sheets()
    elif a.cmd == "contact":
        contact(a.room, a.step, a.t0, a.t1)
    elif a.cmd == "finalize":
        finalize()
    elif a.cmd == "grid":
        grid(a.room, a.step, a.t0 or 2.5)
    elif a.cmd == "crop":
        crop(a.room, a.seat, a.t)


