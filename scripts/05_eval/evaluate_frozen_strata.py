"""Evaluate frozen model predictions on independently defined nature/geography strata."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P2))
sys.path.insert(0, str(P2 / "src"))

from importlib import import_module
from wpac_warning.evaluate import holm_adjust, paired_bss_delta_dev
from wpac_warning.protocol import sha256_array, sha256_file

C = import_module("scripts.06_compare.compare_models_consistent")

DATA = P2 / "data"
OUT = DATA / "analysis" / "population_review"


def scores() -> tuple[dict, dict, str]:
    C.RECON.update(kind="best_loss", tag_suffix="")
    ours, ours_meta = C.load_ours()
    baselines, baseline_thresholds = C.load_baselines()
    ships, finite = C.load_ships()
    wrps1 = C.wrps1_table(ships, finite)
    recon30, recon25 = C.load_recon("kt30"), C.load_recon("2527")
    fav_rows, fav = C.load_frame_availability()
    panel = C.load_panel()
    sweeps30 = {v: C.load_sweep("kt30", v) for v in C.V_KT30}
    sweeps25 = {v: C.load_sweep("2527", v) for v in C.V_2527}
    a = C.build_sample_A(ours, ships, finite, recon30)
    b = C.build_sample_B(ours, ships, finite, recon25, fav_rows, panel)
    sc_a = C.assemble(a["uids"], ours, baselines, ships, finite, sweeps30, wrps1)
    sc_a["y_cma30"] = recon30["test"].set_index("row_uid").loc[
        a["uids"], "ri"].to_numpy()
    sc_b = C.assemble(b["uids"], ours, baselines, ships, finite, sweeps25, wrps1)
    sc_b["y_cma25"] = recon25["test"].set_index("row_uid").loc[
        b["uids"], "ri"].to_numpy()

    full = ours.set_index("row_uid").copy()
    full["p_ours"] = full["p"]
    for name, block in baselines.items():
        full[f"p_{name}"] = block.set_index("row_uid")["p"]
    for col in ("pu", "pl", "p"):
        full[f"wrps1_{col}"] = wrps1["scores"][col]
    full["sid"] = full["sid"].astype(str)
    full_wrps1 = full[full["wrps1_p"].notna()].copy()
    year_map = ours.set_index("row_uid")["storm_year"]
    for frame in (sc_a, sc_b, full, full_wrps1):
        frame["storm_year"] = year_map.reindex(frame.index).astype(int)
    rules = json.loads((P2 / "protocol_locks/comparison_secondary.json").read_text(encoding="utf-8"))
    rules_a = rules["thresholds"]["figures"]["A"]
    native = {"ours": rules_a["ours"],
              **{name: rules_a[name] for name in C.BASELINES}}
    native_wrps1 = {**native, "wrps1_own": rules_a["wrps1_own"],
                    "wrps1_f1": rules_a["wrps1_f1"]}
    return {
        "native": {"label_col": "y_usa", "window": "2020-2024",
                   "scores": full, "rules": native},
        "native_wrps1": {"label_col": "y_usa", "window": "2020-2024",
                         "scores": full_wrps1, "rules": native_wrps1},
        "A": {"label_col": "y_usa", "window": "2020-2024",
              "scores": sc_a, "rules": rules_a},
        "A_cma30": {"label_col": "y_cma30", "window": "2020-2024",
                    "scores": sc_a,
                    "rules": rules["thresholds"]["figures"]["A_cma30_control_cell"]},
        "B": {"label_col": "y_cma25", "window": "2020-2021",
              "scores": sc_b, "rules": rules["thresholds"]["figures"]["B"]},
    }, rules, ours_meta["lock_sha256"]


def strata(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    tropical = frame["NATURE"].eq("TS").to_numpy()
    land = frame["land_at_t0"].to_numpy(dtype=bool)
    geo = frame["geography_class"].astype(str)
    masks = {
        "all": np.ones(len(frame), dtype=bool),
        "tropical_all": tropical,
        "tropical_ocean": tropical & ~land,
        "tropical_land": tropical & land,
        "tropical_reemerged_24h": tropical & frame["reemerged_last24h"].to_numpy(dtype=bool),
        "tropical_landfall_24h": tropical & frame["landfall_last24h"].to_numpy(dtype=bool),
        "non_tropical": ~tropical,
        "non_tropical_land": ~tropical & land,
        "transition_to_tropical_24h": frame["transition_to_TS_24h"].to_numpy(dtype=bool),
        "land_to_tropical_ocean_24h": frame["land_to_tropical_ocean_24h"].to_numpy(dtype=bool),
    }
    for nature in ("DS", "MX", "ET", "NR", "SS"):
        masks[f"nature_{nature}"] = frame["NATURE"].eq(nature).to_numpy()
    for name in ("open_ocean", "coastal_water", "archipelagic_water",
                 "mountainous_coastal_water", "small_island", "mountainous_island",
                 "archipelagic_land", "other_island", "continental_land"):
        masks[f"tropical_{name}"] = tropical & geo.eq(name).to_numpy()
    if "storm_year" not in frame:
        raise ValueError("yearly stratification requires canonical storm_year")
    category_masks = dict(masks)
    for year in sorted(frame["storm_year"].unique()):
        annual = frame["storm_year"].eq(year).to_numpy()
        masks[f"year_{int(year)}"] = annual
        for name, category in category_masks.items():
            if name != "all":
                masks[f"year_{int(year)}__{name}"] = annual & category
    return masks


def join_geography(frame: pd.DataFrame, geo: pd.DataFrame) -> pd.DataFrame:
    labels = geo if geo.index.name == "row_uid" else geo.set_index("row_uid")
    out = frame.join(labels, how="left", validate="one_to_one")
    if out["NATURE"].isna().any() or out["geography_class"].isna().any():
        raise ValueError("geography labels do not cover all prediction rows")
    if not out["sid"].equals(out["SID"].astype(str)):
        raise ValueError("SID disagreement between predictions and geography")
    return out


def evaluate_panel(name: str, block: dict, dev_rate: float,
                   n_boot: int) -> tuple[list, list, dict]:
    masks = strata(block["scores"])
    rows, deltas, keys = [], [], {}
    for stratum, mask in masks.items():
        subset = block["scores"].iloc[np.flatnonzero(mask)].copy()
        if subset.empty:
            continue
        key = f"{name}:{stratum}"
        keys[key] = sha256_array(sorted(subset.index.astype(str)))
        fig = {"key": key, "label": f"frozen {name} / {stratum}",
               "window": block["window"], "label_col": block["label_col"],
               "scores": subset, "rules": block["rules"]}
        for row in C.evaluate_figure(fig, {}).to_dict("records"):
            f1_denominator = 2 * row["tp"] + row["fp"] + row["fn"]
            row["F1"] = (2 * row["tp"] / f1_denominator
                         if f1_denominator else float("nan"))
            row["panel"] = name
            row["stratum"] = stratum
            rows.append(row)
        y = subset[block["label_col"]].to_numpy(dtype=int)
        cluster = subset["sid"].to_numpy(dtype=str)
        ours = subset["p_ours"].to_numpy(dtype=float)
        pvals = {}
        for model, points in block["rules"].items():
            if model == "ours":
                continue
            point = next((p for p in points if model != "wrps1_own"), points[0])
            other = subset[point["score"]].to_numpy(dtype=float)
            delta = paired_bss_delta_dev(y, ours, other, cluster, dev_rate,
                                         n_boot=n_boot, seed=42, alpha=0.10)
            delta.update({"panel": name, "stratum": stratum,
                          "reference": model, "rule": point["rule"],
                          "reference_score": point["score"]})
            deltas.append(delta)
            pvals[len(deltas) - 1] = delta["p_boot"]
        for i, p in holm_adjust(pvals).items():
            deltas[i]["p_holm"] = p
    return rows, deltas, keys


def validate_native(block: dict) -> dict:
    expected = json.loads((DATA / "analysis/eval/main_2024.json").read_text(encoding="utf-8"))
    fig = {"key": "native", "label": "native", "window": "2020-2024",
           "label_col": "y_usa", "scores": block["scores"], "rules": block["rules"]}
    rows = C.evaluate_figure(fig, {})
    actual = rows[rows.model == "ours"].iloc[0]
    assert int(actual.n) == 3004
    assert abs(actual.BSS_dev - expected["metrics"]["all"]["BSS_dev"]) < 1e-6
    assert int(actual.tp) == expected["metrics"]["all"]["tp"]
    result = {"n": int(actual.n), "ours_BSS_dev": float(actual.BSS_dev),
              "tp": int(actual.tp), "matches_original": True}
    for year in range(2020, 2025):
        annual = block["scores"][block["scores"]["storm_year"] == year]
        annual_fig = {**fig, "scores": annual}
        row = C.evaluate_figure(annual_fig, {})
        row = row[row.model == "ours"].iloc[0]
        target = expected["metrics"][f"year{year}"]
        assert abs(row.BSS_dev - target["BSS_dev"]) < 1e-6
        assert int(row.tp) == target["tp"]
        result[f"year{year}"] = {"n": int(row.n), "BSS_dev": float(row.BSS_dev),
                                 "matches_original": True}
    return result


def validate_comparison(blocks: dict) -> dict:
    checks = {}
    for name, figure, filename in (
            ("A", "A", "table_figA_best_loss.csv"),
            ("A_cma30", "A_cma30", "table_figA_best_loss.csv"),
            ("B", "B", "table_figB_best_loss.csv")):
        block = blocks[name]
        fig = {"key": figure, "label": figure, "window": block["window"],
               "label_col": block["label_col"], "scores": block["scores"],
               "rules": block["rules"]}
        actual = C.evaluate_figure(fig, {})
        expected = pd.read_csv(DATA / "analysis/compare" / filename)
        expected = expected[expected.figure == figure]
        left = actual.set_index(["model", "rule"])
        right = expected.set_index(["model", "rule"])
        if len(left) != len(right) or not left.index.equals(right.index):
            raise ValueError(f"{name}: model/rule identities differ from original")
        for col in ("tp", "fp", "fn", "tn", "POD", "FARate", "FARatio", "CSI"):
            if not np.allclose(left[col], right[col], atol=1e-8, rtol=0):
                raise ValueError(f"{name}: original {col} reproduction failed")
        if not np.allclose(left["BSS_dev"], right["BSS_dev"], atol=1e-4, rtol=0):
            raise ValueError(f"{name}: original BSS reproduction failed")
        checks[name] = {"n": int(len(block["scores"])),
                        "model_rules": len(left), "matches_original": True}
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geography", default=str(OUT / "row_geography.parquet"))
    parser.add_argument("--out", default=str(OUT / "frozen_strata"))
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    blocks, comparison_lock, original_lock = scores()
    geo = pd.read_parquet(args.geography)
    dev = json.loads((DATA / "analysis/eval/main_2024.json").read_text(encoding="utf-8"))
    dev_rate = float(dev["dev_rate"]["dev_rate"])
    C.DEV_RATE = dev_rate
    native_check = validate_native(blocks["native"])
    comparison_check = validate_comparison(blocks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics, differences, key_hashes = [], [], {}
    for name, block in blocks.items():
        block["scores"] = join_geography(block["scores"], geo)
        rows, deltas, keys = evaluate_panel(name, block, dev_rate, args.n_boot)
        metrics.extend(rows)
        differences.extend(deltas)
        key_hashes.update(keys)
    metric_frame = pd.DataFrame(metrics)
    delta_frame = pd.DataFrame(differences)
    metric_frame.to_csv(out / "metrics_by_stratum.csv", index=False)
    delta_frame.to_csv(out / "paired_bss_differences.csv", index=False)
    metric_frame[metric_frame.model == "ours"].to_csv(
        out / "cvri_summary.csv", index=False)
    for name, block in blocks.items():
        keep = ["sid", "storm_year", "NATURE", "land_at_t0", "geography_class",
                "land_polygon_area_km2", "n_land_polygons_2deg",
                "land_fraction_0_2deg", "own_land_relief_0_2deg_m",
                "reemerged_last24h", "NATURE_F24", "land_f24",
                "transition_to_TS_24h", "land_to_tropical_ocean_24h",
                block["label_col"], "p_ours"]
        block["scores"][keep].to_parquet(out / f"rows_{name}.parquet")
    manifest = {
        "schema": "frozen_stratified_evaluation_v1",
        "training": "none; original frozen predictions only",
        "original_protocol": "holdout_masked_v1",
        "original_final_lock_sha256": original_lock,
        "comparison_lock": {"path": "protocol_locks/comparison_secondary.json",
                            "sha256": sha256_file(P2 / "protocol_locks/comparison_secondary.json")},
        "geography": {"path": str(Path(args.geography).relative_to(P2)),
                      "sha256": sha256_file(args.geography)},
        "ritcf_checkpoint": "best_loss",
        "ritcf_input_notes": C.RECON_WARNINGS,
        "thresholds": "original locked/public/inner-derived rules; no test tuning",
        "future_metadata_role": "24 h nature/land fields describe realised outcomes only; never inputs or training filters",
        "dev_rate": dev_rate,
        "bootstrap": {"n_boot": args.n_boot, "seed": 42, "alpha": 0.10,
                      "cluster": "SID", "adjustment": "Holm within each stratum"},
        "native_reproduction": native_check,
        "comparison_reproduction": comparison_check,
        "row_key_sha256": key_hashes,
        "code": {"path": "scripts/05_eval/evaluate_frozen_strata.py",
                 "sha256": sha256_file(__file__)},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(metric_frame[metric_frame.model == "ours"][
        ["panel", "stratum", "n", "base_rate", "BSS_dev", "F1", "POD", "FARate"]
    ].to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
