"""Test the saved controllers without TensorFlow, and close the loop on Reacher3.

The notebooks move the simulated end effector with ``x = x + dx``: the network is
called, but its answer never changes the position, so every run "converges". Here the
joints are really moved by the predicted ``dq`` and the new position comes from the
forward kinematics of the arm, the way it would on a robot.

Reacher3 is a planar arm with three links. The link length (0.30 m each) was recovered
from the data: with it, the forward kinematics reproduces the recorded x, y.

Usage (from the repository root):
    pip install -r requirements.txt
    python src/closed_loop.py                      # test scores + closed loop
    python src/closed_loop.py --gif docs/reach.gif # also draws six random targets
"""

from __future__ import annotations

import argparse
import json
import pickle
import warnings
from pathlib import Path

import h5py
import numpy as np
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent.parent
LINK = 0.30                                      # metres, Reacher3
Q_MIN = np.array([-np.pi, -1.8, -1.8])           # joint limits used in the notebook
Q_MAX = -Q_MIN
DQ_MAX = np.radians(10)                          # largest joint step used in the notebook


class SavedMLP:
    """A Keras Sequential of Dense layers read from the .h5 file and run with NumPy."""

    def __init__(self, robot: int):
        folder = ROOT / "models" / f"Reacher{robot}"
        with h5py.File(folder / f"reacher{robot}_model.h5") as f:
            weights: dict[str, np.ndarray] = {}
            f["model_weights"].visititems(
                lambda _, node: weights.__setitem__(node.name, node[()]) if isinstance(node, h5py.Dataset) else None
            )
            layers = json.loads(f.attrs["model_config"])["config"]["layers"]
        self.layers = []
        for layer in layers:
            if layer["class_name"] != "Dense":
                continue
            name = layer["config"]["name"]
            get = lambda kind: next(v for k, v in weights.items() if f"/{name}/" in k and kind in k)
            self.layers.append((get("kernel"), get("bias"), layer["config"]["activation"]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")       # scalers were pickled with another scikit-learn
            self.sx = pickle.loads((folder / f"scalerX{robot}.pkl").read_bytes())
            self.sy = pickle.loads((folder / f"scalerY{robot}.pkl").read_bytes())

    def scaled(self, h: np.ndarray) -> np.ndarray:
        for kernel, bias, activation in self.layers:
            h = h @ kernel + bias
            if activation == "relu":
                h = np.maximum(h, 0)
            elif activation != "linear":
                raise ValueError(f"activation not supported: {activation}")
        return h

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.scaled((x - self.sx.mean_) / self.sx.scale_) * self.sy.scale_ + self.sy.mean_


def test_r2(robot: int) -> float:
    """R2 of the saved model on the test set, in real units (radians)."""
    folder = ROOT / "data" / "Processed" / f"Reacher{robot}"
    x, y = (pickle.loads((folder / f"{v}{robot}_test_s.pkl").read_bytes()) for v in "XY")
    net = SavedMLP(robot)
    back = lambda s: s * net.sy.scale_ + net.sy.mean_
    return r2_score(back(y), back(net.scaled(x)))


def forward(q: np.ndarray) -> np.ndarray:
    """End effector position of Reacher3 for joint angles of shape (n, 3)."""
    angles = np.cumsum(q, axis=1)
    return LINK * np.c_[np.cos(angles).sum(1), np.sin(angles).sum(1)]


def reach(net: SavedMLP, q0: np.ndarray, target: np.ndarray, step: float, tol: float, max_iter: int):
    """Follow each target in straight steps. Returns arrival flags, final errors and the path of q."""
    q, arrived, path = q0.copy(), np.zeros(len(q0), bool), [q0.copy()]
    for _ in range(max_iter):
        x = forward(q)
        gap = target - x
        dist = np.linalg.norm(gap, axis=1)
        arrived |= dist <= tol
        if arrived.all():
            break
        dx = gap / np.maximum(dist, 1e-9)[:, None] * np.minimum(step, dist)[:, None]
        dq = np.clip(net(np.c_[x, q, dx]), -DQ_MAX, DQ_MAX)
        q = np.where(arrived[:, None], q, np.clip(q + dq, Q_MIN, Q_MAX))
        path.append(q.copy())
    return arrived, np.linalg.norm(target - forward(q), axis=1), np.array(path)


def random_task(n: int, seed: int):
    rng = np.random.default_rng(seed)
    return rng.uniform(Q_MIN, Q_MAX, (n, 3)), forward(rng.uniform(Q_MIN, Q_MAX, (n, 3)))


def draw_gif(net: SavedMLP, out: Path, step: float, tol: float, seed: int, frames: int = 80) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    q0, target = random_task(6, seed)
    arrived, _, path = reach(net, q0, target, step, tol, max_iter=frames)
    path = np.concatenate([path, np.repeat(path[-1:], max(0, frames + 1 - len(path)), axis=0)])
    tip = np.array([forward(q) for q in path])
    done_at = [next((k for k in range(len(tip)) if np.linalg.norm(tip[k, i] - target[i]) <= tol), None) for i in range(6)]

    fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.2), dpi=100)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.03, hspace=0.12)
    artists = []
    for i, ax in enumerate(axes.flat):
        ax.set(xlim=(-0.98, 0.98), ylim=(-0.98, 0.98), aspect="equal", xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_color("#e3e3e3")
        ax.add_patch(plt.Circle((0, 0), 0.9, fill=False, color="#ededed", lw=1))
        ax.plot(*target[i], marker="+", ms=13, mew=2, color="#191919", zorder=2)
        trace, = ax.plot([], [], lw=1.6, color="#84b9f3", zorder=1)
        arm, = ax.plot([], [], lw=5, color="#257de0", marker="o", ms=7, mfc="white", mew=2, solid_capstyle="round", zorder=3)
        label = ax.text(0.03, 0.92, "", transform=ax.transAxes, va="baseline", fontsize=9, color="#444444")
        artists.append((trace, arm, label))

    def update(k: int):
        for i, (trace, arm, label) in enumerate(artists):
            angles = np.cumsum(path[k, i])
            arm.set_data(np.r_[0, LINK * np.cumsum(np.cos(angles))], np.r_[0, LINK * np.cumsum(np.sin(angles))])
            trace.set_data(tip[: k + 1, i, 0], tip[: k + 1, i, 1])
            reached = done_at[i] is not None and k >= done_at[i]
            arm.set_color("#0aac23" if reached else "#257de0")
            error = np.linalg.norm(tip[k, i] - target[i]) * 1000
            label.set_text(f"reached in {done_at[i]} steps" if reached else f"error {error:.0f} mm")
        return []

    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=list(range(frames + 1)) + [frames] * 18).save(out, writer=PillowWriter(fps=14))
    plt.close(fig)
    print(f"GIF saved to {out} ({arrived.sum()} of 6 targets reached)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", type=int, default=1000, help="random start/target pairs")
    parser.add_argument("--tol", type=float, default=0.005, help="arrival tolerance, metres")
    parser.add_argument("--steps", type=float, nargs="+", default=[0.002, 0.01, 0.03, 0.05, 0.08], help="Cartesian step, metres")
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gif", type=Path, help="draw six runs to this file")
    parser.add_argument("--gif-seed", type=int, default=7)
    args = parser.parse_args()

    print("Saved models, test set")
    for robot in (3, 4, 6):
        print(f"  Reacher{robot}  R2 = {test_r2(robot):.4f}")

    net = SavedMLP(3)
    q0, target = random_task(args.targets, args.seed)
    print(f"\nReacher3, closed loop: {args.targets} random targets, tolerance {args.tol * 1000:.0f} mm")
    print(f"  {'step (mm)':>10}{'reached':>10}{'median error (mm)':>20}")
    for step in args.steps:
        arrived, error, _ = reach(net, q0, target, step, args.tol, args.max_iter)
        print(f"  {step * 1000:>10.0f}{arrived.mean():>10.1%}{np.median(error) * 1000:>20.1f}")

    if args.gif:
        draw_gif(net, args.gif, step=0.05, tol=args.tol, seed=args.gif_seed)


if __name__ == "__main__":
    main()
