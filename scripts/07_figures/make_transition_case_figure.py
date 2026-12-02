"""Plot north-up TBB snapshots and frozen holdout predictions for three cases."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

P2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P2 / "src"))
from wpac_warning.protocol import sha256_file
from wpac_warning.frame_store import frame_array_path, require_frame_time_path

ROOT = P2 / "data/analysis/population_review"
FRAMES = P2 / "data/global_hursat/frames_qc"
OUT = P2 / "data/analysis/figures_pub/fig_transition_cases"
TBB_CMAP = plt.get_cmap("gray_r").copy()
TBB_CMAP.set_bad("#eeeeee")
TBB_NORM = Normalize(vmin=190, vmax=310)
CASES = [
    {"name": "Surigae", "year": 2021, "sid": "2021102N06144",
     "snapshots": [("2021-04-16 12:00", "RI"),
                   ("2021-04-17 12:00", "Peak intensity")]},
    {"name": "Rai", "year": 2021, "sid": "2021346N05145",
     "snapshots": [("2021-12-15 12:00", "First RI"),
                   ("2021-12-18 12:00", "South China Sea")]},
    {"name": "Noru", "year": 2022, "sid": "2022264N17132",
     "snapshots": [("2022-09-23 18:00", "Extreme RI"),
                   ("2022-09-26 06:00", "Subsequent RI")]},
]


def north_up_snapshot(sid, stamp):
    array = np.load(frame_array_path(FRAMES, sid), mmap_mode="r")
    times = np.load(require_frame_time_path(FRAMES, sid))
    indices = np.flatnonzero(times == np.datetime64(stamp))
    if len(indices) != 1:
        raise ValueError(f"{sid} {stamp}: expected one QC frame, got {len(indices)}")
    return np.flipud(np.asarray(array[indices[0]], dtype=np.float32))


def main(rows_only=False) -> int:
    geo = pd.read_parquet(ROOT / "row_geography.parquet")
    geo["ISO_TIME"] = pd.to_datetime(geo["ISO_TIME"], utc=True)
    z = np.load(P2 / "data/test/holdout_masked_v1/main.npz", allow_pickle=True)
    frame = pd.DataFrame({
        "row_uid": z["row_uid"].astype(str), "p": z["p"].astype(float),
        "y": z["y"].astype(int), "SID": z["sid"].astype(str),
        "ISO_TIME": pd.to_datetime(z["iso_time"].astype(str), utc=True),
    }).merge(geo, on=["SID", "ISO_TIME"], validate="one_to_one")
    frame["evaluation"] = "test"
    threshold = float(z["threshold"])
    case_rows = []
    for case in CASES:
        block = frame[frame.SID == case["sid"]].sort_values("ISO_TIME").copy()
        assert not block.empty and block.evaluation.eq("test").all()
        case_rows.append(block)
    pd.concat(case_rows, ignore_index=True).to_csv(
        ROOT / "transition_case_rows.csv", index=False)
    if rows_only:
        print(f"wrote {ROOT / 'transition_case_rows.csv'}")
        return 0

    raw_path = P2 / "data/phase1/processed_masked/holdout_fit0017/panel/wpac_tc_dataset_processed.parquet"
    raw = pd.read_parquet(raw_path, columns=["SID", "ISO_TIME", "VMAX"])
    raw["ISO_TIME"] = pd.to_datetime(raw["ISO_TIME"], utc=True)
    wind = {(r.SID, r.ISO_TIME): float(r.VMAX) for r in raw.itertuples()}

    fig = plt.figure(figsize=(10.2, 8.7), layout="constrained")
    grid = fig.add_gridspec(3, 3, width_ratios=[1.0, 1.0, 1.8])
    tbb_axes = []
    image = None
    snapshot_records = []
    letters = "abcdefghi"
    for row, case in enumerate(CASES):
        block = frame[frame.SID == case["sid"]].sort_values("ISO_TIME")
        name = f"{case['name']} ({case['year']})"
        for column, (stamp, phase) in enumerate(case["snapshots"]):
            record = block[block.ISO_TIME == pd.Timestamp(stamp, tz="UTC")].iloc[0]
            future = wind.get((case["sid"], pd.Timestamp(stamp, tz="UTC")
                               + pd.Timedelta(hours=24)), np.nan)
            dv = future - record.USA_WIND
            assert np.isfinite(dv)
            ax = fig.add_subplot(grid[row, column])
            tbb_axes.append(ax)
            image = ax.imshow(north_up_snapshot(case["sid"], stamp),
                              cmap=TBB_CMAP, norm=TBB_NORM)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")
            letter = letters[row * 3 + column]
            ax.set_title(f"{letter}  {name}: {phase}", loc="left",
                         fontsize=8.5, pad=12)
            ax.text(0.0, 1.01,
                    f"{pd.Timestamp(stamp).strftime('%d %b, %H UTC')}  "
                    f"$p={record.p:.3f}$  "
                    r"$\Delta V_{24}^{\mathrm{raw}}"
                    f"={dv:+.0f}$ kt",
                    transform=ax.transAxes, fontsize=7.2, va="bottom")
            snapshot_records.append({
                "SID": case["sid"], "time": stamp, "phase": phase,
                "p": float(record.p), "DV24_kt": float(dv),
                "USA_WIND_kt": float(record.USA_WIND),
                "geography": str(record.geography_class),
                "display": "north-up flipud",
            })

        ax = fig.add_subplot(grid[row, 2])
        times = block.ISO_TIME.dt.tz_localize(None)
        ax.plot(times, block.p, color="#12659a", lw=1.8, label="CVRI-Ens probability")
        ax.axhline(threshold, color="#b03a2e", ls="--", lw=1.0,
                   label=f"Threshold {threshold:.3f}")
        ri = block[block.y == 1]
        ax.scatter(ri.ISO_TIME.dt.tz_localize(None), ri.p, s=27, color="#238b45",
                   zorder=4, label="RI at $t+24$ h")
        for stamp, phase in case["snapshots"]:
            when = pd.Timestamp(stamp)
            ax.axvline(when, color="#999999", lw=0.65, ls=":", zorder=1)
            ax.annotate(phase, (when, 0.98), xytext=(2, -2),
                        textcoords="offset points", rotation=90,
                        fontsize=6.5, color="#666666", va="top", ha="left")
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("RI probability")
        letter = letters[row * 3 + 2]
        ax.set_title(f"{letter}  {name}: frozen warning probabilities",
                     loc="left", fontsize=10)
        ax.grid(alpha=0.2)
        days = max(1, (times.max() - times.min()).days)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, int(np.ceil(days / 6)))))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.tick_params(axis="x", labelsize=8)
        ax2 = ax.twinx()
        ax2.plot(times, block.USA_WIND, color="#777777", lw=0.9, ls="--")
        ax2.set_ylabel("USA wind (kt)", color="#666666")
        wind_axis_max = int(np.ceil(max(75, block.USA_WIND.max() * 1.1) / 10.0) * 10)
        ax2.set_ylim(0, wind_axis_max)
        ax2.tick_params(axis="y", colors="#666666")
        ax2.spines["right"].set_visible(True)
        if row == 0:
            ax.legend(loc="upper left", fontsize=7, frameon=False)

    colorbar = fig.colorbar(image, ax=tbb_axes, orientation="horizontal",
                            fraction=0.045, pad=0.025, aspect=35,
                            ticks=[190, 220, 250, 280, 310])
    colorbar.set_label("Brightness temperature (K)")
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=240)
    manifest = {
        "main_predictions": "data/test/holdout_masked_v1/main.npz",
        "main_sha256": sha256_file(P2 / "data/test/holdout_masked_v1/main.npz"),
        "geography_sha256": sha256_file(ROOT / "row_geography.parquet"),
        "code_path": "scripts/07_figures/make_transition_case_figure.py",
        "code_sha256": sha256_file(__file__),
        "threshold": threshold,
        "display_orientation": "north-up flipud of lat-ascending HURSAT IRWIN; model inputs unchanged",
        "tbb_color_scale": {"min_K": 190, "max_K": 310, "cmap": "gray_r"},
        "frames": {case["sid"]: sha256_file(frame_array_path(FRAMES, case["sid"]))
                   for case in CASES},
        "cases": [{"SID": case["sid"], "name": case["name"], "year": case["year"],
                   "evaluation": "test", "role": "illustrative"} for case in CASES],
        "snapshots": snapshot_records,
    }
    (ROOT / "transition_case_figure_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {OUT.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-only", action="store_true",
                        help="rebuild the numeric case table without satellite frames")
    args = parser.parse_args()
    raise SystemExit(main(rows_only=args.rows_only))
