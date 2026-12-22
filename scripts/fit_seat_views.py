"""Fit one camera view per real seat; writes data/behavior/seat_views.json and check_views.png."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from classroom_monitor.behavior_model.dataset import neutral_frames
from classroom_monitor.behavior_model.ntu_source import load_ntu_cache
from classroom_monitor.behavior_model.skeleton import BONES, JOINTS
from classroom_monitor.behavior_model.view import seat_reference_poses
from classroom_monitor.behavior_model.view_fit import fit_all, neutral_pose, project_normalised, save_views

REAL = [Path(f"data/behavior/real/classroom-0{i}.npz") for i in (1, 2, 3)]


def pick_seats(views) -> list:
    """Two seats per image corner (far/near x left/right), the second from another room when possible."""
    pos = np.array([[v.position[0] / 1920.0, v.position[1] / 1080.0] for v in views])
    chosen: list = []
    for cx, cy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        order = [int(k) for k in np.argsort(np.hypot(pos[:, 0] - cx, pos[:, 1] - cy)) if int(k) not in chosen]
        first = order[0]
        second = next((k for k in order[1:] if views[k].room != views[first].room), order[1])
        chosen += [first, second]
    return chosen


def plot(refs, views, pose, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, k in zip(axes.ravel(), pick_seats(views)):
        r, v = refs[k], views[k]
        fit = project_normalised(pose, v.elevation, v.azimuth, v.roll)[0]
        for a, b in BONES:  # each bone is (joint_a, joint_b), indices into JOINTS
            ax.plot([r.pose[a, 0], r.pose[b, 0]], [r.pose[a, 1], r.pose[b, 1]], "b-", lw=2)
            ax.plot([fit[a, 0], fit[b, 0]], [fit[a, 1], fit[b, 1]], "r--", lw=2)
        ax.scatter(r.pose[:, 0], r.pose[:, 1], c="b", s=18)
        ax.scatter(fit[:, 0], fit[:, 1], c="r", s=18)
        ax.annotate("head", r.pose[0], fontsize=7)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(f"{v.seat_code[-14:]}  el={v.elevation:.0f} az={v.azimuth:.0f} roll={v.roll:.0f}\n"
                     f"res={v.residual:.2f} at x={v.position[0]:.0f} y={v.position[1]:.0f}", fontsize=9)
    fig.suptitle("blue = real seat reference pose, red dashed = fitted NTU neutral pose (shoulder widths, y down)")
    fig.tight_layout()
    fig.savefig(path, dpi=80)


def main() -> None:
    cache = load_ntu_cache()
    pose = neutral_pose(neutral_frames(cache))
    print("neutral pose (m, body frame):")
    for n, p in zip(JOINTS, pose):
        print(f"  {n:11s} {np.round(p, 3)}")
    refs = seat_reference_poses(REAL)
    views = fit_all(pose, refs)
    save_views(views, pose)
    res = np.array([v.residual for v in views])
    print(f"{len(views)} seats")
    for name in ("elevation", "azimuth", "roll", "residual"):
        a = np.array([getattr(v, name) for v in views])
        print(f"{name:10s} min {a.min():7.2f} p10 {np.percentile(a, 10):7.2f} median {np.median(a):7.2f} "
              f"p90 {np.percentile(a, 90):7.2f} max {a.max():7.2f}")
    bad = [v for v in views if v.residual > 2.0 * np.median(res)]
    print("flagged (residual > 2x median):", [(v.seat_code[-14:], round(v.residual, 3), round(v.elevation), round(v.azimuth), round(v.roll)) for v in bad])
    edge = [v.seat_code[-14:] for v in views if v.elevation in (0.0, 85.0) or abs(v.azimuth) == 90 or abs(v.roll) == 25]
    print("seats at a range limit:", edge)
    plot(refs, views, pose, "data/behavior/check_views.png")
    k = pick_seats(views)[0]
    print("check seat", views[k].seat_code, "\n real:", np.round(refs[k].pose, 2).tolist(),
          "\n fit :", np.round(project_normalised(pose, views[k].elevation, views[k].azimuth, views[k].roll)[0], 2).tolist())


if __name__ == "__main__":
    main()
