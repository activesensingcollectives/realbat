"""
Compare the ground-truth validation with the simulated localisation error.

1. Reads validation_summary_clean.csv (the sessions to keep) and, for every
   source position, pools the localised points of all its sessions
   (S25, S25_1, S25_2, ... share the same r, theta, phi) from
   validation_points.csv and keeps the N_BEST points with the smallest 3D error.

2. Takes the simulated array SIM_ARR_ID from the simulation folder SIM_DIR
   (tests/simulations/results/SIM_x/array_shapes.csv) and re-runs the same
   noisy simulation of tests/simulations/array_shape.py with that geometry,
   both on the simulation source grid and on the ground-truth source positions
   (the SIM folder only stores per-array statistics, not per-source errors).

3. The ground-truth sources are moved into the frame of the simulated array
   with a rigid fit (Kabsch) of the measured mics onto the simulated ones, so
   theta / phi are computed in the same frame for measured and simulated data.

4. Plots error vs theta (split at R_SPLIT), vs distance, vs phi and measured vs
   simulated at the same positions.

Outputs (in tests/validation/comparison/<SIM name>/):
    sim_vs_gt.png             summary figure
    sim_vs_gt_positions.csv   one row per source position (measured + simulated)

Usage (from the repo root, with the project environment active):
    python tests/validation/compare_sim_validation.py
"""

import contextlib
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive: figures are only saved to disk

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

VALIDATION_DIR = Path(__file__).resolve().parent
SIMULATIONS_DIR = VALIDATION_DIR.parent / "simulations"
sys.path.insert(0, str(VALIDATION_DIR))
sys.path.insert(0, str(SIMULATIONS_DIR))

import sim_localisation_weighted_mpr2003 as mpr  # noqa: E402
from run_validation import load_ground_truth  # noqa: E402

# %% SETTINGS
SUMMARY_CSV = VALIDATION_DIR / "validation_summary_clean.csv"
POINTS_CSV = VALIDATION_DIR / "validation_points.csv"
SIM_DIR = SIMULATIONS_DIR / "results" / "SIM_2"
SIM_ARR_ID = 7  # measured_triangle: the array used for the ground truth
OUT_DIR = VALIDATION_DIR / "comparison" / SIM_DIR.name

N_BEST = 8  # best localised points kept for every source position
R_SPLIT = 4.0  # in meters, distance classes: r < R_SPLIT and r >= R_SPLIT

# same parameters as tests/simulations/array_shape.py
NOISE_AMOUNT = 0.01  # in meters
N_ITERATIONS = 10  # number of iterations for each source
SOURCES_DENSITY = 1
MAX_DISTANCE = 10.0  # in meters
MIN_DISTANCE = 2.0  # in meters
PLOT_Y_LIMIT = 3  # in meters
SEED = 0

CLASS_COLORS = {"near": "tab:blue", "far": "tab:orange"}


# %% FUNCTIONS
def r_class(r):
    return np.where(np.asarray(r) < R_SPLIT, "near", "far")


def class_label(c):
    return f"r < {R_SPLIT:g} m" if c == "near" else f"r ≥ {R_SPLIT:g} m"


def kabsch(src, dst):
    """Rotation R and translation t so that R @ src_i + t ~ dst_i."""
    src_c, dst_c = src.mean(axis=0), dst.mean(axis=0)
    h = (src - src_c).T @ (dst - dst_c)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1, 1, d]) @ u.T
    return rot, dst_c - rot @ src_c


def to_spherical(xyz):
    """r, theta [rad] from +z, phi [rad] in [0, 2pi) from +x (simulation frame)."""
    xyz = np.atleast_2d(xyz)
    r = np.linalg.norm(xyz, axis=1)
    theta = np.arccos(np.clip(xyz[:, 2] / r, -1, 1))
    phi = np.mod(np.arctan2(xyz[:, 1], xyz[:, 0]), 2 * np.pi)
    return r, theta, phi


def simulation_grid():
    """Same source volume of tests/simulations/array_shape.py."""
    sources = []
    r_values = np.linspace(
        MIN_DISTANCE,
        MAX_DISTANCE,
        int((MAX_DISTANCE - MIN_DISTANCE) * SOURCES_DENSITY + 1),
    )
    for r in r_values:
        for theta in np.linspace(0, np.pi / 2, int(r * SOURCES_DENSITY) + 1):
            for phi in np.linspace(
                0,
                2 * np.pi,
                max((int(r * np.sin(theta) * 4 * SOURCES_DENSITY), 1)),
                endpoint=False,
            ):
                sources.append(
                    (
                        r * np.sin(theta) * np.cos(phi),
                        r * np.sin(theta) * np.sin(phi),
                        r * np.cos(theta),
                        r,
                        theta,
                        phi,
                    )
                )
    return pd.DataFrame(sources, columns=["x", "y", "z", "r", "theta", "phi"])


def simulate(mic_array, positions, rng):
    """Noisy localisation error as in array_shape.py: mean over N_ITERATIONS of
    the non-NaN errors, NaN if every iteration failed."""
    errors, fails = [], []
    for i, source_pos in enumerate(positions):
        toas = np.linalg.norm(mic_array - source_pos, axis=1)
        rds = toas[1:] - toas[0]  # relative to mic 0
        it_err = []
        n_fail = 0
        for it in range(N_ITERATIONS):
            noisy_rds = rds + rng.normal(0, NOISE_AMOUNT, rds.shape)
            with contextlib.redirect_stdout(io.StringIO()):  # MPR is verbose
                loc = np.array(
                    mpr.tristar_mellen_pachter(mic_array, noisy_rds, f"{i}.{it}"),
                    dtype=float,
                ).reshape(-1)
            if loc.size > 0 and np.isfinite(loc[:3]).all():
                it_err.append(np.linalg.norm(loc[:3] - source_pos))
            else:
                n_fail += 1
        errors.append(np.mean(it_err) if it_err else np.nan)
        fails.append(n_fail)
    return np.array(errors), np.array(fails)


def median_by(df, key, value):
    g = df.groupby(key)[value]
    return pd.DataFrame(
        {
            "median": g.median(),
            "q25": g.quantile(0.25),
            "q75": g.quantile(0.75),
        }
    ).reset_index()


# %% GROUND TRUTH: best N_BEST points for every source position
summary = pd.read_csv(SUMMARY_CSV)
points = pd.read_csv(POINTS_CSV)
points = points[points["file"].isin(summary["file"])]
points = points[points["err_3d"].notna()]

best = (
    points.sort_values("err_3d")
    .groupby("source_id", group_keys=False)
    .head(N_BEST)
    .sort_values(["source_id", "err_3d"])
)

gt_pos = (
    best.groupby("source_id")
    .agg(
        files=("file", lambda f: " ".join(sorted(set(f)))),
        n_used=("err_3d", "size"),
        gt_x=("gt_x", "first"),
        gt_y=("gt_y", "first"),
        gt_z=("gt_z", "first"),
        gt_err_median=("err_3d", "median"),
        gt_err_mean=("err_3d", "mean"),
        gt_err_q25=("err_3d", lambda e: e.quantile(0.25)),
        gt_err_q75=("err_3d", lambda e: e.quantile(0.75)),
    )
    .reset_index()
)
gt_pos["n_available"] = (
    points.groupby("source_id").size().reindex(gt_pos["source_id"]).to_numpy()
)

# %% SIMULATED ARRAY and frame alignment
sim_arrays = pd.read_csv(SIM_DIR / "array_shapes.csv")
this_array = sim_arrays[sim_arrays["arr_id"] == SIM_ARR_ID].sort_values("mic_id")
if this_array.empty:
    raise ValueError(f"Array {SIM_ARR_ID} not found in {SIM_DIR / 'array_shapes.csv'}")
sim_mics = this_array[["x", "y", "z"]].to_numpy(dtype=float)
arr_name = (
    f"array {SIM_ARR_ID} - {this_array['shape'].iloc[0]} "
    f"[{this_array['n_mic'].iloc[0]} mic / {this_array['sep'].iloc[0]} sep / "
    f"{this_array['depth'].iloc[0]} depth]"
)

gt_mics, _ = load_ground_truth()
if gt_mics.shape != sim_mics.shape:
    raise ValueError(
        f"Ground truth has {len(gt_mics)} mics, simulated array has {len(sim_mics)}"
    )
rot, trans = kabsch(gt_mics, sim_mics)
fit_residual = np.linalg.norm(gt_mics @ rot.T + trans - sim_mics, axis=1)
print(
    f"mic fit residual [m]: max {fit_residual.max():.4f}, "
    f"mean {fit_residual.mean():.4f}"
)

gt_xyz = gt_pos[["gt_x", "gt_y", "gt_z"]].to_numpy(dtype=float) @ rot.T + trans
gt_pos[["x", "y", "z"]] = gt_xyz
gt_pos["r"], gt_pos["theta"], gt_pos["phi"] = to_spherical(gt_xyz)
gt_pos["class"] = r_class(gt_pos["r"])

# %% SIMULATION (grid + ground-truth positions)
rng = np.random.default_rng(SEED)
grid = simulation_grid()
print(f"simulating {len(grid)} grid sources and {len(gt_pos)} ground-truth sources")
grid["noisy_error"], grid["fails"] = simulate(
    sim_mics, grid[["x", "y", "z"]].to_numpy(dtype=float), rng
)
grid["class"] = r_class(grid["r"])
gt_pos["sim_err"], gt_pos["sim_fails"] = simulate(sim_mics, gt_xyz, rng)

# per-array statistics stored by the simulation, as a check of the re-run
sim_results = pd.read_csv(SIM_DIR / "results.csv")
stored = sim_results[sim_results["arr_id"] == SIM_ARR_ID]
if not stored.empty:
    print(
        f"noisy median error: {SIM_DIR.name} {stored['noisy_error_median'].iloc[0]:.3f} m,"
        f" re-run {grid['noisy_error'].median():.3f} m"
    )

OUT_DIR.mkdir(parents=True, exist_ok=True)
out_cols = [
    "source_id", "files", "n_available", "n_used", "r", "theta", "phi", "class",
    "gt_err_median", "gt_err_mean", "gt_err_q25", "gt_err_q75", "sim_err", "sim_fails",
]  # fmt: skip
csv_out = gt_pos[out_cols].copy()
csv_out["theta"] = np.degrees(csv_out["theta"])
csv_out["phi"] = np.degrees(csv_out["phi"])
csv_out.rename(columns={"theta": "theta_deg", "phi": "phi_deg"}).to_csv(
    OUT_DIR / "sim_vs_gt_positions.csv", index=False
)

# %% PLOTS
colmap = mcolors.LinearSegmentedColormap.from_list("green_red", ["green", "red"])
col_norm = mcolors.Normalize(vmin=0, vmax=100)

img = plt.figure(figsize=(22, 16))
gs = img.add_gridspec(2, 3, width_ratios=[1, 1, 1], height_ratios=[1, 1])

## array + ground-truth positions coloured by error (% of distance)
arr_ax = img.add_subplot(gs[0, 0], projection="3d")
arr_ax.set_title("Array shape and ground-truth sources\n(colour: median error / r)")
arr_ax.scatter(sim_mics[:, 0], sim_mics[:, 1], sim_mics[:, 2], c="k", s=40)
for m_id, (x, y, z) in enumerate(sim_mics):
    arr_ax.plot([0, x], [0, y], [0, z], c="k", alpha=0.6)
    arr_ax.text(x, y, z, f"{SIM_ARR_ID}.{m_id}", fontsize=8)
sc = arr_ax.scatter(
    gt_pos["x"],
    gt_pos["y"],
    gt_pos["z"],
    c=(gt_pos["gt_err_median"] / gt_pos["r"] * 100).clip(0, 100),
    cmap=colmap,
    norm=col_norm,
    s=60,
)
for row in gt_pos.itertuples():
    arr_ax.text(row.x, row.y, row.z, f"S{row.source_id}", fontsize=8)
img.colorbar(sc, ax=arr_ax, shrink=0.6, label="error [% of r]")
all_xyz = np.vstack((sim_mics, gt_xyz, np.zeros((1, 3))))
lo, hi = all_xyz.min(axis=0) - 0.5, all_xyz.max(axis=0) + 0.5
arr_ax.set_xlim(lo[0], hi[0])
arr_ax.set_ylim(lo[1], hi[1])
arr_ax.set_zlim(min(lo[2], 0), hi[2])
arr_ax.set_box_aspect(tuple(hi - np.minimum(lo, [lo[0], lo[1], 0])))
arr_ax.set_xlabel("x")
arr_ax.set_ylabel("y")
arr_ax.set_zlabel("z")

## error vs theta (cartesian), split by distance
theta_ax = img.add_subplot(gs[0, 1])
theta_ax.set_title(f"Localization error vs theta (best {N_BEST} points per position)")
for c in ("near", "far"):
    color = CLASS_COLORS[c]
    g = grid[grid["class"] == c].copy()
    g["noisy_error"] = g["noisy_error"].fillna(10)  # failed = 10 m, as in the sim
    stats = median_by(g, "theta", "noisy_error")
    t_deg = np.degrees(stats["theta"])
    theta_ax.plot(t_deg, stats["median"], color=color, label=f"sim {class_label(c)}")
    theta_ax.fill_between(t_deg, stats["q25"], stats["q75"], color=color, alpha=0.15)
    m = gt_pos[gt_pos["class"] == c]
    theta_ax.errorbar(
        np.degrees(m["theta"]),
        m["gt_err_median"],
        yerr=[m["gt_err_median"] - m["gt_err_q25"], m["gt_err_q75"] - m["gt_err_median"]],
        fmt="o",
        color=color,
        mec="k",
        capsize=3,
        label=f"ground truth {class_label(c)}",
    )
theta_ax.set_yscale("log")
theta_ax.set_ylim(0.01, 10)
theta_ax.set_xlim(0, max(90, np.degrees(gt_pos["theta"].max()) + 5))
theta_ax.set_xlabel("Theta (deg)")
theta_ax.set_ylabel("Localization error (m)")
theta_ax.grid(True, which="both", alpha=0.3)
theta_ax.legend()

## error vs theta (polar, as in the simulation figures)
polar_ax = img.add_subplot(gs[0, 2], projection="polar")
polar_ax.set_title("Localization error vs Theta [log scale]")
for c in ("near", "far"):
    color = CLASS_COLORS[c]
    g = grid[grid["class"] == c].copy()
    g["noisy_error"] = g["noisy_error"].fillna(10)
    stats = median_by(g, "theta", "noisy_error")
    theta = stats["theta"].to_numpy()
    error = np.maximum(stats["median"].to_numpy(), 0.001)
    if len(theta) > 2:
        theta_smooth = np.linspace(theta.min(), theta.max(), 200)
        polar_ax.plot(
            theta_smooth,
            PchipInterpolator(theta, error)(theta_smooth),
            color=color,
            label=f"sim {class_label(c)}",
        )
    m = gt_pos[gt_pos["class"] == c]
    polar_ax.scatter(
        m["theta"], m["gt_err_median"], color=color, edgecolors="k", s=50,
        label=f"ground truth {class_label(c)}",
    )  # fmt: skip
polar_ax.set_thetalim(0, max(np.pi / 2, gt_pos["theta"].max() + 0.05))
polar_ax.set_rscale("log")
polar_ax.set_rmin(0.001)
polar_ax.set_rmax(10)
polar_ax.set_theta_zero_location("N")
polar_ax.set_theta_direction(-1)
polar_ax.set_xlabel("Theta (deg)")
polar_ax.legend(loc="lower left", fontsize=8)

## error vs distance
dist_ax = img.add_subplot(gs[1, 0])
dist_ax.set_title("Localization error vs Distance")
dist_ax.plot(grid["r"], grid["noisy_error"], "o", color="gray", alpha=0.2, label="sim")
sim_r = median_by(grid.fillna({"noisy_error": 10}), "r", "noisy_error")
dist_ax.plot(sim_r["r"], sim_r["median"], color="k", label="sim median")
for c in ("near", "far"):
    m = gt_pos[gt_pos["class"] == c]
    dist_ax.errorbar(
        m["r"],
        m["gt_err_median"],
        yerr=[m["gt_err_median"] - m["gt_err_q25"], m["gt_err_q75"] - m["gt_err_median"]],
        fmt="o",
        color=CLASS_COLORS[c],
        mec="k",
        capsize=3,
        label=f"ground truth {class_label(c)}",
    )
dist_ax.axvline(R_SPLIT, color="k", linestyle="--", linewidth=1)
dist_ax.set_ylim(0, PLOT_Y_LIMIT)
dist_ax.set_xlabel("Distance (m)")
dist_ax.set_ylabel("Localization error (m)")
dist_ax.legend()

## error vs phi (polar)
phi_ax = img.add_subplot(gs[1, 1], projection="polar")
phi_ax.set_title("Localization error vs Phi [log scale]")
phi_bins = np.linspace(0, 2 * np.pi, 25)
for c in ("near", "far"):
    color = CLASS_COLORS[c]
    g = grid[(grid["class"] == c) & (grid["theta"] > 0)].copy()
    g["phi_bin"] = pd.cut(g["phi"], phi_bins, labels=False, include_lowest=True)
    stats = g.groupby("phi_bin")["noisy_error"].median().dropna()
    centers = (phi_bins[:-1] + phi_bins[1:])[stats.index.astype(int)] / 2
    phi_ax.plot(
        np.append(centers, centers[0]),
        np.maximum(np.append(stats.to_numpy(), stats.iloc[0]), 0.001),
        color=color,
        label=f"sim {class_label(c)}",
    )
    m = gt_pos[gt_pos["class"] == c]
    phi_ax.scatter(
        m["phi"], m["gt_err_median"], color=color, edgecolors="k", s=50,
        label=f"ground truth {class_label(c)}",
    )  # fmt: skip
for x, y, _ in sim_mics:
    if x == 0 and y == 0:
        continue
    phi_ax.axvline(np.mod(np.arctan2(y, x), 2 * np.pi), linestyle="--", linewidth=1, color="red")
phi_ax.set_rscale("log")
phi_ax.set_rmin(0.001)
phi_ax.set_rmax(10)
phi_ax.set_theta_zero_location("N")
phi_ax.set_theta_direction(-1)
phi_ax.set_xlabel("Phi (deg)")
phi_ax.legend(loc="lower left", fontsize=8)

## measured vs simulated at the same positions
cmp_ax = img.add_subplot(gs[1, 2])
cmp_ax.set_title("Ground truth vs simulated error at the same positions")
for c in ("near", "far"):
    m = gt_pos[gt_pos["class"] == c]
    cmp_ax.scatter(
        m["sim_err"], m["gt_err_median"], color=CLASS_COLORS[c], edgecolors="k", s=50,
        label=class_label(c),
    )  # fmt: skip
for row in gt_pos.itertuples():
    if np.isfinite(row.sim_err):
        cmp_ax.annotate(f"S{row.source_id}", (row.sim_err, row.gt_err_median), fontsize=8,
                        xytext=(3, 3), textcoords="offset points")  # fmt: skip
cmp_ax.plot([0.001, 10], [0.001, 10], "k--", linewidth=1, label="y = x")
cmp_ax.set_xscale("log")
cmp_ax.set_yscale("log")
cmp_ax.set_xlim(0.01, 10)
cmp_ax.set_ylim(0.01, 10)
cmp_ax.set_xlabel("Simulated error (m)")
cmp_ax.set_ylabel(f"Ground-truth median error, best {N_BEST} (m)")
cmp_ax.grid(True, which="both", alpha=0.3)
cmp_ax.legend()

img.suptitle(
    f"{SIM_DIR.name} {arr_name} vs ground truth [noise: {NOISE_AMOUNT*1000:.1f} mm]\n"
    f"GT median error: {gt_pos['gt_err_median'].median():.3f} m over {len(gt_pos)} "
    f"positions, sim median error: {grid['noisy_error'].median():.3f} m",
    fontsize=18,
    fontweight="bold",
)
img.tight_layout(rect=(0, 0, 1, 0.95))
img.savefig(OUT_DIR / "sim_vs_gt.png", dpi=300)
plt.close(img)

print(f"\nSaved sim_vs_gt.png and sim_vs_gt_positions.csv in {OUT_DIR}")
print(
    csv_out[["source_id", "n_used", "r", "theta", "class", "gt_err_median", "sim_err"]]
    .round(3)
    .to_string(index=False)
)
