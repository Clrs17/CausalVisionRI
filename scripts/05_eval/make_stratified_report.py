"""Generate the standalone frozen-stratification report from evaluated artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P2))
sys.path.insert(0, str(P2 / "src"))
from importlib import import_module
from wpac_warning.protocol import sha256_file

frozen_panel_scores = import_module("scripts.05_eval.evaluate_frozen_strata").scores

ROOT = P2 / "data/analysis/population_review"
EVAL = ROOT / "frozen_strata"
OUT = ROOT / "stratified_report.tex"

LABELS = {
    "all": "All records",
    "tropical_all": "TS at $t$",
    "tropical_ocean": "TS over water at $t$",
    "tropical_land": "TS over land at $t$",
    "tropical_reemerged_24h": "TS, re-emerged over water within 24 h",
    "tropical_landfall_24h": "TS, landfall within 24 h",
    "non_tropical": "Non-TS at $t$",
    "non_tropical_land": "Non-TS over land at $t$",
    "transition_to_tropical_24h": "Non-TS at $t$ $\\rightarrow$ TS at $t+24$ h",
    "land_to_tropical_ocean_24h": "Land non-TS $\\rightarrow$ ocean TS at $t+24$ h",
    "nature_DS": "Disturbance (DS)",
    "nature_MX": "Mixed (MX)",
    "nature_ET": "Extratropical (ET)",
    "nature_SS": "Subtropical (SS)",
    "tropical_open_ocean": "TS, open ocean",
    "tropical_coastal_water": "TS, coastal water",
    "tropical_archipelagic_water": "TS, archipelagic water",
    "tropical_mountainous_coastal_water": "TS, mountainous coastal water",
    "tropical_small_island": "TS, small island",
    "tropical_mountainous_island": "TS, mountainous island",
    "tropical_archipelagic_land": "TS, archipelagic land",
    "tropical_other_island": "TS, other island",
    "tropical_continental_land": "TS, continental land",
}
ORDER = list(LABELS)


def f(value, digits=3):
    return "--" if pd.isna(value) else f"{float(value):.{digits}f}"


def esc(text):
    return str(text).replace("&", "\\&").replace("_", "\\_").replace("%", "\\%")


def metrics_rows(metrics, panel, model):
    block = metrics[(metrics.panel == panel) & (metrics.model == model)]
    return {row.stratum: row for row in block.itertuples()}


def delta_row(deltas, panel, stratum, reference):
    q = deltas[(deltas.panel == panel) & (deltas.stratum == stratum)
               & (deltas.reference == reference)]
    if q.empty:
        return None
    row = q.iloc[0]
    return f"{row.delta:+.3f} [{row.ci_lo:+.3f}, {row.ci_hi:+.3f}]"


def metric_table(block):
    lines = [r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{longtable}{lrrrrrrrr}", r"\toprule",
             r"Stratum & $n$ & RI & BSS$_{dev}$ & F1 & POD & FARate & FARatio & CSI \\",
             r"\midrule", r"\endfirsthead",
             r"\toprule", r"Stratum & $n$ & RI & BSS$_{dev}$ & F1 & POD & FARate & FARatio & CSI \\",
             r"\midrule", r"\endhead"]
    for name in ORDER:
        if name not in block:
            continue
        row = block[name]
        mark = r"$^{\dagger}$" if row.n < 30 else ""
        lines.append(f"{LABELS[name]}{mark} & {row.n} & {row.n_RI} & {f(row.BSS_dev)} & "
                     f"{f(row.F1)} & {f(row.POD)} & {f(row.FARate)} & {f(row.FARatio)} & {f(row.CSI)} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(lines)


def comparison_table(ours, deltas):
    names = ["all", "tropical_all", "tropical_ocean", "tropical_open_ocean",
             "tropical_archipelagic_water", "tropical_land",
             "tropical_reemerged_24h", "transition_to_tropical_24h", "non_tropical"]
    lines = [r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{longtable}{p{3.7cm}p{1.6cm}p{1.6cm}p{3.5cm}p{3.5cm}}", r"\toprule",
             r"Stratum & CVRI & SHIPS-12 COHC & $\Delta$BSS [90\% CI] & $\Delta$BSS vs WRPS1 [90\% CI] \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             r"Stratum & CVRI & SHIPS-12 COHC & $\Delta$BSS [90\% CI] & $\Delta$BSS vs WRPS1 [90\% CI] \\",
             r"\midrule", r"\endhead"]
    for name in names:
        row = ours[name]
        ships = metrics_rows(metrics, "native", "baseline_ships12_lda_cohc")[name]
        wrps_delta = delta_row(deltas, "native_wrps1", name, "wrps1_f1")
        lines.append(f"{LABELS[name]} & {f(row.BSS_dev)} & {f(ships.BSS_dev)} & "
                     f"{delta_row(deltas, 'native', name, 'baseline_ships12_lda_cohc')} & {wrps_delta} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(lines)


def main_strata_table(metrics, deltas):
    ours = metrics_rows(metrics, "native", "ours")
    groups = [
        ("Storm phase", ["all", "tropical_all", "non_tropical", "nature_DS", "nature_MX"]),
        ("Geography among TS records", [
            "tropical_ocean", "tropical_land", "tropical_open_ocean",
            "tropical_coastal_water", "tropical_archipelagic_water",
            "tropical_mountainous_coastal_water", "tropical_mountainous_island",
            "tropical_continental_land",
        ]),
        ("Transition history and realized transition", [
            "tropical_reemerged_24h", "tropical_landfall_24h",
            "transition_to_tropical_24h",
        ]),
    ]
    lines = [
        "% Generated by scripts/make_stratified_report.py -- do not edit by hand.",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{p{3.7cm}rrrp{3.45cm}p{3.45cm}}",
        r"\toprule",
        r"Stratum & $n$(RI) & BSS & F1 & $\Delta$BSS vs SHIPS-12 COHC [90\% CI] & $\Delta$BSS vs WRPS1 [90\% CI] \\",
        r"\midrule",
    ]
    for heading, names in groups:
        lines.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{heading}}}}} \\")
        for name in names:
            row = ours[name]
            assert row.n >= 30, f"main-table stratum is too small: {name}"
            label = LABELS[name].replace(" at $t$", "").replace("TS, ", "")
            label = label[:1].upper() + label[1:]
            if name == "transition_to_tropical_24h":
                label = r"Non-TS $\rightarrow$ TS within 24 h"
            ships_delta = delta_row(deltas, "native", name, "baseline_ships12_lda_cohc")
            wrps_delta = delta_row(deltas, "native_wrps1", name, "wrps1_f1")
            assert ships_delta and wrps_delta, f"missing paired contrast: {name}"
            lines.append(
                f"{label} & {row.n} ({row.n_RI}) & {f(row.BSS_dev)} & {f(row.F1)} & "
                f"{ships_delta} & {wrps_delta} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def all_reference_table(metrics):
    lines = [r"\begin{longtable}{lllrrrrrr}", r"\toprule",
             r"Panel & Model & Rule & $n$ & BSS$_{dev}$ & F1 & POD & FARate & FARatio \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             r"Panel & Model & Rule & $n$ & BSS$_{dev}$ & F1 & POD & FARate & FARatio \\",
             r"\midrule", r"\endhead"]
    for panel in ("A", "A_cma30", "B"):
        for row in metrics[(metrics.panel == panel) & (metrics.stratum == "all")].itertuples():
            model = esc(row.model)
            rule = esc(row.rule)
            lines.append(f"{esc(panel)} & {model} & {rule} & {row.n} & {f(row.BSS_dev)} & "
                         f"{f(row.F1)} & {f(row.POD)} & {f(row.FARate)} & {f(row.FARatio)} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(lines)


def yearly_cvri_table(metrics):
    lines = [r"\begin{longtable}{rrrrrrrrr}", r"\toprule",
             r"Year & $n$ & RI & BSS$_{dev}$ & F1 & POD & FARate & FARatio & CSI \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             r"Year & $n$ & RI & BSS$_{dev}$ & F1 & POD & FARate & FARatio & CSI \\",
             r"\midrule", r"\endhead"]
    for year in range(2020, 2025):
        row = metrics[(metrics.panel == "native") & (metrics.model == "ours")
                      & (metrics.stratum == f"year_{year}")].iloc[0]
        lines.append(f"{year} & {row.n} & {row.n_RI} & {f(row.BSS_dev)} & {f(row.F1)} & "
                     f"{f(row.POD)} & {f(row.FARate)} & {f(row.FARatio)} & {f(row.CSI)} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(lines)


def yearly_comparison_table(metrics, deltas):
    lines = [r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{longtable}{p{3.7cm}p{1.6cm}p{1.6cm}p{3.5cm}p{3.5cm}}", r"\toprule",
             r"Year & CVRI & SHIPS-12 COHC & $\Delta$BSS [90\% CI] & $\Delta$BSS vs WRPS1 [90\% CI] \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             r"Year & CVRI & SHIPS-12 COHC & $\Delta$BSS [90\% CI] & $\Delta$BSS vs WRPS1 [90\% CI] \\",
             r"\midrule", r"\endhead"]
    for year in range(2020, 2025):
        name = f"year_{year}"
        row = metrics[(metrics.panel == "native") & (metrics.model == "ours")
                      & (metrics.stratum == name)].iloc[0]
        ships = metrics[(metrics.panel == "native")
                        & (metrics.model == "baseline_ships12_lda_cohc")
                        & (metrics.stratum == name)].iloc[0]
        lines.append(f"{year} & {f(row.BSS_dev)} & {f(ships.BSS_dev)} & "
                     f"{delta_row(deltas, 'native', name, 'baseline_ships12_lda_cohc')} & "
                     f"{delta_row(deltas, 'native_wrps1', name, 'wrps1_f1')} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(lines)


def yearly_reference_table(metrics):
    lines = [r"\scriptsize",
             r"\begin{longtable}{llp{6.2cm}rrrrrrr}", r"\toprule",
             r"Panel & Year & Model / rule & $n$ & RI & BSS$_{dev}$ & F1 & POD & FARate & FARatio \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             r"Panel & Year & Model / rule & $n$ & RI & BSS$_{dev}$ & F1 & POD & FARate & FARatio \\",
             r"\midrule", r"\endhead"]
    for panel in ("native", "native_wrps1", "A", "A_cma30", "B"):
        for year in range(2020, 2025):
            block = metrics[(metrics.panel == panel)
                            & (metrics.stratum == f"year_{year}")]
            for row in block.itertuples():
                if panel == "native_wrps1" and not row.model.startswith("wrps1"):
                    continue
                model_rule = esc(row.model).replace(r"\_", " ") + " / " + esc(row.rule)
                lines.append(f"{esc(panel)} & {year} & {model_rule} & {row.n} & {row.n_RI} & "
                             f"{f(row.BSS_dev)} & {f(row.F1)} & {f(row.POD)} & "
                             f"{f(row.FARate)} & {f(row.FARatio)} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(lines)


def annual_class_comparison_table(metrics):
    ours = metrics_rows(metrics, "native", "ours")
    ships = metrics_rows(metrics, "native", "baseline_ships12_lda_cohc")
    wrps = metrics_rows(metrics, "native_wrps1", "wrps1_f1")
    lr = metrics_rows(metrics, "native", "baseline_lr")
    lda = metrics_rows(metrics, "native", "baseline_lda")
    ohcd = metrics_rows(metrics, "native", "baseline_ships12_lda")
    ritcf = metrics_rows(metrics, "A", "ritcf_V4direct")
    lines = [r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{longtable}{lp{3.7cm}rrrrrrrrr}", r"\toprule",
             r"Year & Category & $n$ & RI & CVRI & LR & LDA & OHCD & COHC & WRPS1 & RITCF-dir \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             r"Year & Category & $n$ & RI & CVRI & LR & LDA & OHCD & COHC & WRPS1 & RITCF-dir \\",
             r"\midrule", r"\endhead"]
    for year in range(2020, 2025):
        for name in ORDER:
            if name == "all":
                continue
            key = f"year_{year}__{name}"
            if key not in ours:
                continue
            row = ours[key]
            mark = r"$^{\dagger}$" if row.n < 30 else ""
            values = [row.BSS_dev, lr[key].BSS_dev, lda[key].BSS_dev,
                      ohcd[key].BSS_dev, ships[key].BSS_dev,
                      wrps[key].BSS_dev if key in wrps else None,
                      ritcf[key].BSS_dev if key in ritcf else None]
            values = " & ".join(f(v) for v in values)
            lines.append(f"{year} & {LABELS[name]}{mark} & {row.n} & {row.n_RI} & {values} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(lines)


def annual_class_reference_bss(metrics):
    lines = [r"\scriptsize",
             r"\begin{longtable}{llp{3.2cm}p{5.5cm}rrr}", r"\toprule",
             r"Panel & Year & Category & Model / rule & $n$ & RI & BSS$_{dev}$ \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             r"Panel & Year & Category & Model / rule & $n$ & RI & BSS$_{dev}$ \\",
             r"\midrule", r"\endhead"]
    for panel in ("native", "native_wrps1", "A", "A_cma30", "B"):
        block = metrics[metrics.panel == panel]
        for year in range(2020, 2025):
            for name in ORDER:
                if name == "all":
                    continue
                key = f"year_{year}__{name}"
                for row in block[block.stratum == key].itertuples():
                    if panel == "native_wrps1" and not row.model.startswith("wrps1"):
                        continue
                    model_rule = esc(row.model).replace(r"\_", " ") + " / " + esc(row.rule)
                    mark = r"$^{\dagger}$" if row.n < 30 else ""
                    lines.append(f"{esc(panel)} & {year} & {LABELS[name]}{mark} & "
                                 f"{model_rule} & {row.n} & {row.n_RI} & {f(row.BSS_dev)} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(lines)


def case_table(geo, raw_wind, predictions, names):
    cases = [("Surigae (2021)", "2021102N06144", "2021-04-15 12:00"),
             ("Surigae (2021)", "2021102N06144", "2021-04-16 12:00"),
             ("Surigae (2021), peak intensity", "2021102N06144", "2021-04-17 12:00"),
             ("Rai (2021), first RI", "2021346N05145", "2021-12-15 12:00"),
             ("Rai (2021), secondary RI", "2021346N05145", "2021-12-17 12:00"),
             ("Rai (2021), South China Sea", "2021346N05145", "2021-12-18 12:00"),
             ("Noru (2022), early RI onset", "2022264N17132", "2022-09-23 06:00"),
             ("Noru (2022), extreme RI", "2022264N17132", "2022-09-23 18:00"),
             ("Noru (2022), subsequent RI", "2022264N17132", "2022-09-26 06:00"),
             ("Higos (2020)", "2020229N18123", "2020-08-17 00:00"),
             ("Higos (2020), subsequent RI", "2020229N18123", "2020-08-17 18:00"),
             ("Noul (2020)", "2020258N11127", "2020-09-14 18:00")]
    lookup = geo.set_index(["SID", geo.ISO_TIME.dt.strftime("%Y-%m-%d %H:%M")])
    lines = [r"\begin{longtable}{lllrrr}", r"\toprule",
             r"Case & Initial state & State at $t+24$ h & $\Delta V_{24}^{\mathrm{raw}}$ (kt) & $p$(RI) & Detection \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             r"Case & Initial state & State at $t+24$ h & $\Delta V_{24}^{\mathrm{raw}}$ (kt) & $p$(RI) & Detection \\",
             r"\midrule", r"\endhead"]
    threshold = float(predictions["threshold"])
    for label, sid, stamp in cases:
        row = lookup.loc[(sid, stamp)]
        future_wind = raw_wind.get((sid, pd.Timestamp(stamp, tz="UTC") + pd.Timedelta(hours=24)), np.nan)
        dv = future_wind - row.USA_WIND
        key = f"{sid}|{stamp.replace(' ', 'T')}:00Z"
        if key in predictions:
            p, y = predictions[key]
            result = ("detected" if p >= threshold else "missed") if y else (
                "false alarm" if p >= threshold else "below threshold")
            ptext = f(p)
        else:
            result, ptext = "not evaluated", "--"
        state = f"{row.NATURE}, {row.geography_class.replace('_', ' ')}"
        future = f"{row.NATURE_F24}, {'land' if bool(row.land_f24) else 'water'}"
        lines.append(f"{label} & {state} & {future} & {f(dv, 0)} & {ptext} & {result} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(lines)


def noru_reference_comparison():
    panel = frozen_panel_scores()[0]["A"]
    row = panel["scores"].loc["2022264N17132|2022-09-26T06:00:00Z"]
    assert int(row.y_usa) == 1
    references = [
        ("CVRI-Ens", "ours"),
        ("Logistic regression", "baseline_lr"),
        ("LDA (21 panel predictors)", "baseline_lda"),
        ("SHIPS-12 LDA (OHCD)", "baseline_ships12_lda"),
        ("SHIPS-12 LDA (COHC)", "baseline_ships12_lda_cohc"),
        ("WRPS1 (public rule)", "wrps1_own"),
        ("WRPS1 (inner-F1 rule)", "wrps1_f1"),
        ("RITCF V1 (6/10 votes)", "ritcf_V1"),
        ("RITCF V2 (6/10 votes)", "ritcf_V2"),
        ("RITCF V3 (6/10 votes)", "ritcf_V3"),
        ("RITCF V4 direct", "ritcf_V4direct"),
    ]
    lines = [r"\begin{longtable}{lrrl}", r"\toprule",
             r"Model & Probability & Threshold & Outcome \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             r"Model & Probability & Threshold & Outcome \\",
             r"\midrule", r"\endhead"]
    for label, model in references:
        points = panel["rules"][model]
        point = next((p for p in points if model != "wrps1_own"), points[0])
        probability = float(row[point["score"]])
        threshold = float(point["threshold"])
        detected = probability >= threshold
        assert detected if model == "ours" else not detected, (label, probability, threshold)
        lines.append(f"{label} & {f(probability)} & {f(threshold)} & "
                     f"{'detected' if detected else 'below threshold'} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return with_caption(
        "\n".join(lines),
        r"\textbf{Reference-system forecasts for Noru's South China Sea RI.} At 06 UTC on 26 September 2022, Noru intensified by 55~kt over the next 24~h. Probabilities and thresholds retain their original operating rules. CVRI-Ens detects the event; every reference system remains below its threshold.",
        "tab:noru_reference")


def case_reference_comparison():
    panel = frozen_panel_scores()[0]["A"]
    if not (ROOT / "transition_case_rows.csv").is_file():
        import_module("scripts.07_figures.make_transition_case_figure").main(rows_only=True)
    scores = panel["scores"]
    case_rows = pd.read_csv(ROOT / "transition_case_rows.csv").set_index("row_uid_x")
    raw_path = P2 / "data/phase1/processed_masked/holdout_fit0017/panel/wpac_tc_dataset_processed.parquet"
    raw = pd.read_parquet(raw_path, columns=["SID", "ISO_TIME", "VMAX"])
    raw["ISO_TIME"] = pd.to_datetime(raw["ISO_TIME"], utc=True)
    wind = {(r.SID, r.ISO_TIME): float(r.VMAX) for r in raw.itertuples()}
    cases = [("Surigae (2021)", "2021102N06144", stamp) for stamp in (
        "2021-04-15 12:00", "2021-04-15 18:00", "2021-04-16 00:00",
        "2021-04-16 06:00", "2021-04-16 12:00", "2021-04-16 18:00",
        "2021-04-17 00:00")]
    cases += [("Rai (2021), first RI", "2021346N05145", "2021-12-15 12:00"),
              ("Rai (2021), secondary RI", "2021346N05145", "2021-12-17 12:00"),
              ("Rai (2021), weakening", "2021346N05145", "2021-12-18 12:00")]
    models = [
        ("CVRI-Ens", "ours"),
        ("Logistic regression", "baseline_lr"),
        ("LDA (21 panel predictors)", "baseline_lda"),
        ("SHIPS-12 LDA (OHCD)", "baseline_ships12_lda"),
        ("SHIPS-12 LDA (COHC)", "baseline_ships12_lda_cohc"),
        ("WRPS1 (public rule)", "wrps1_own"),
        ("WRPS1 (inner-F1 rule)", "wrps1_f1"),
        ("RITCF V1 (6/10 votes)", "ritcf_V1"),
        ("RITCF V2 (6/10 votes)", "ritcf_V2"),
        ("RITCF V3 (6/10 votes)", "ritcf_V3"),
        ("RITCF V4 direct", "ritcf_V4direct"),
    ]
    records = []
    for case, sid, stamp in cases:
        uid = f"{sid}|{stamp.replace(' ', 'T')}:00Z"
        assert uid in scores.index and uid in case_rows.index, uid
        current = case_rows.loc[uid]
        time = pd.Timestamp(stamp, tz="UTC")
        dv = wind[(sid, time + pd.Timedelta(hours=24))] - float(current.USA_WIND)
        expected_ri = case != "Rai (2021), weakening"
        assert int(current.y) == int(expected_ri) and (dv >= 30) == expected_ri
        for label, model in models:
            points = panel["rules"][model]
            point = next((p for p in points if p["family"] == "public"), points[0])
            probability = float(scores.loc[uid, point["score"]])
            assert np.isfinite(probability), (uid, model)
            threshold = float(point["threshold"])
            records.append({"case": case, "row_uid": uid, "DV24_kt": dv,
                            "y": int(current.y), "model": label,
                            "rule": point["rule"], "score": point["score"],
                            "probability": probability, "threshold": threshold,
                            "alert": probability >= threshold})
    audit = pd.DataFrame(records)
    audit.to_csv(ROOT / "case_reference_audit.csv", index=False)
    lines = [r"\begin{longtable}{lcccc}", r"\toprule",
             r"Model & Surigae RI & Rai first RI & \begin{tabular}[t]{@{}c@{}}Rai secondary\\RI\end{tabular} & \begin{tabular}[t]{@{}c@{}}Rai\\weakening\end{tabular} \\",
             r" & detections (of 7) & (30 kt) & (50 kt) & ($-$55 kt) \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             r"Model & Surigae RI & Rai first RI & \begin{tabular}[t]{@{}c@{}}Rai secondary\\RI\end{tabular} & \begin{tabular}[t]{@{}c@{}}Rai\\weakening\end{tabular} \\",
             r" & detections (of 7) & (30 kt) & (50 kt) & ($-$55 kt) \\",
             r"\midrule", r"\endhead"]
    for label, _ in models:
        block = audit[audit.model == label]
        surigae = block[block.case == "Surigae (2021)"]
        first = block[block.case == "Rai (2021), first RI"].iloc[0]
        second = block[block.case == "Rai (2021), secondary RI"].iloc[0]
        weakening = block[block.case == "Rai (2021), weakening"].iloc[0]
        lines.append(f"{label} & {int(surigae.alert.sum())}/7 & "
                     f"{'detected' if first.alert else 'missed'} & "
                     f"{'detected' if second.alert else 'missed'} & "
                     f"{'RI alert' if weakening.alert else 'no RI alert'}" + r"\\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    caption = ("Reference-system detections for Surigae (2021) and Rai (2021) under the USA 30-kt label and each model's original operating rule. Surigae includes seven RI initializations from 12 UTC on 15 April to 00 UTC on 17 April. Rai uses 12 UTC on 15, 17 and 18 December, respectively; the last is a non-RI record followed by a 55-kt decrease, so `RI alert' denotes a false alarm. RITCF entries are reconstructions using their public or validation-derived rules. The tabulated intensity change is the unmodified USA-wind change used for RI verification, not the clipped auxiliary target. Full probabilities, thresholds and timestamps are in case\\_reference\\_audit.csv.")
    tex = with_caption("\n".join(lines), caption, "tab:case_reference")
    (P2 / "data/analysis/case_reference_audit.tex").write_text(tex, encoding="utf-8")
    return tex


def with_caption(table, caption, label):
    lines = table.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(r"\begin{longtable}"):
            lines.insert(i + 1, rf"\caption{{{caption}}}\label{{{label}}}\\")
            break
    return "\n".join(lines)


def build_sm(metrics, deltas, geo, raw_wind, predictions):
    ours = metrics_rows(metrics, "native", "ours")
    parts = [r"""% Generated by scripts/make_stratified_report.py -- do not edit by hand.
\subsection*{Supplementary Note S6: Full-path, geographic and yearly evaluation}

The stratification is descriptive and uses the same frozen predictions as the
main analysis. It does not define a new training cohort, checkpoint or
threshold. The complete year-by-class matrix and paired bootstrap differences
are provided in \texttt{annual\_class\_bss.csv} and
\texttt{annual\_class\_paired\_bss.csv}. Every model within a panel is evaluated
on identical rows and under its original operating rule. Small groups are shown
explicitly rather than being used to infer population-level skill.

Land identity uses GSHHG 2.3.7 level-1 polygons at full resolution, rasterized
at 0.01$^\circ$ with smaller polygons taking precedence on overlaps. Relief is
SRTM15 v2.5.5 at 2 arc minutes. Neighbourhoods are 2$^\circ$ circles sampled at
0.1$^\circ$ intervals. Open ocean has no land polygon in that neighborhood;
coastal and archipelagic water have 1--2 and at least 3 neighboring polygons.
Mountainous coastal water has local relief of at least 1000 m. Continental land
has area at least $10^6$ km$^2$. Mountainous islands have own-polygon relief of
at least 1000 m; archipelagic land has at least 3 nearby polygons and less than
1000 m of own-polygon relief. Small islands have area below 1000 km$^2$ and
fewer than 3 nearby polygons. Other islands form a separate class, absent from
this test set. Tropical ocean and land are determined by the point land mask.
Recent re-emergence means a land-to-water transition within 24 h before the
forecast time. Non-tropical-to-tropical transition requires non-TS at $t$ and
TS at $t+24$ h; a separate class additionally requires land at $t$ and water at
$t+24$ h. Future metadata describe realized outcomes only.

Data sources: \href{https://github.com/GenericMappingTools/gshhg-gmt/releases/tag/2.3.7}{GSHHG 2.3.7 release}
and \href{https://www.star.nesdis.noaa.gov/data/socd3/lsa/gmtdata/earth_relief_02m.grd}{SRTM15 v2.5.5 relief grid}.

The overall stratified metrics are in Table~\ref{tab:sm_strata}. The complete
annual class-specific BSS comparison is in Table~\ref{tab:sm_year_class}.
Table~\ref{tab:sm_baseline_year} then reports every original model and rule by
year, including all RITCF variants. Case-level audits are in
Table~\ref{tab:sm_cases}. The shared CMA panels contain no RI events in their
non-TS groups and no rows in the land-non-TS-to-ocean-TS group, so those cases
cannot be evaluated under the reconstructed CMA sample without recovering
additional best-track entries. The USA and CMA sources therefore provide
different early-transition coverage.
""",
        with_caption(metric_table(ours),
                     r"\textbf{CVRI-Ens performance by storm phase, geography and transition.} All rows use frozen predictions, development-climatology BSS$_{dev}$ and the 0.225 warning threshold. A dagger marks fewer than 30 records, shown for description rather than population inference. A dash marks a ratio whose denominator is zero.",
                     "tab:sm_strata"),
        with_caption(annual_class_comparison_table(metrics),
                     r"\textbf{Annual class-specific BSS for CVRI-Ens and reference models.} OHCD and COHC are the two SHIPS-12 oceanic variants. WRPS1 uses its shared sample and original threshold; RITCF-dir is the direct classifier on the USA-30 panel. All other RITCF variants are in the annual matrix. A dagger marks fewer than 30 records.",
                     "tab:sm_year_class"),
        with_caption(yearly_reference_table(metrics),
                     r"\textbf{Annual performance of all models and operating rules.} Native, WRPS1-shared, USA-30, CMA-30 and CMA-25.27 panels retain their distinct record sets and thresholds. Metrics are BSS$_{dev}$, F1, POD, FARate and FARatio.",
                     "tab:sm_baseline_year"),
        with_caption(case_table(geo, raw_wind, predictions, {}),
                     r"\textbf{Case audits using frozen test predictions.} Phanfone (2019) is an inner-year track audit only and has no test predictions. $\Delta V_{24}^{\mathrm{raw}}$ is the unmodified USA-wind change used for RI verification, not the clipped auxiliary target $\Delta V_{24}$.",
                     "tab:sm_cases"),
        noru_reference_comparison(),
        case_reference_comparison(),
    ]
    return "\n\n".join(parts) + "\n"


def main() -> int:
    global metrics
    metrics = pd.read_csv(EVAL / "metrics_by_stratum.csv")
    deltas = pd.read_csv(EVAL / "paired_bss_differences.csv")
    metrics[metrics.stratum.str.contains("__", regex=False)].to_csv(
        EVAL / "annual_class_bss.csv", index=False)
    deltas[deltas.stratum.str.contains("__", regex=False)].to_csv(
        EVAL / "annual_class_paired_bss.csv", index=False)
    geo = pd.read_parquet(ROOT / "row_geography.parquet")
    geo["ISO_TIME"] = pd.to_datetime(geo["ISO_TIME"], utc=True)
    z = np.load(P2 / "data/test/holdout_masked_v1/main.npz", allow_pickle=True)
    predictions = {str(uid): (float(p), int(y)) for uid, p, y in
                   zip(z["row_uid"], z["p"], z["y"])}
    predictions["threshold"] = float(z["threshold"])
    raw = pd.read_parquet(P2 / "data/phase1/processed_masked/holdout_fit0017/panel/wpac_tc_dataset_processed.parquet",
                          columns=["SID", "ISO_TIME", "VMAX"])
    raw["ISO_TIME"] = pd.to_datetime(raw["ISO_TIME"], utc=True)
    raw_wind = {(r.SID, r.ISO_TIME): float(r.VMAX) for r in raw.itertuples()}
    ours = metrics_rows(metrics, "native", "ours")
    transitions = ours["transition_to_tropical_24h"]
    non_tropical = ours["non_tropical"]
    parts = [r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{graphicx}
\usepackage[margin=0.75in]{geometry}
\usepackage{url}
\usepackage{caption}
\captionsetup{font=small,labelfont=bf}
\newcommand{\dv}{\ensuremath{\Delta V_{24}}}
\title{Frozen-prediction stratification of rapid-intensification warning\\
{\large Supplementary analysis of CausalVisionRI and reference systems}}
\author{}
\date{\today}
\begin{document}
\maketitle

\section{Scope and protocol}
This is a separate, descriptive stratification of the frozen 2020--2024 predictions.
It does not retrain a model, change a checkpoint, or tune a threshold on the test set.
The original 3,004-row evaluation and the original reference-sample intersections are
reproduced before any stratification. The original ensemble threshold is 0.225.
The $t+24$ h nature and land fields describe realized transition outcomes only; they
are not model inputs or sample filters.

\section{Geographical definitions}
Storm nature uses IBTrACS \texttt{NATURE} at the forecast initial time, with USA
1-min wind for the RI label. Land identity is derived from full-resolution GSHHG
2.3.7 level-1 polygons, rasterized at 0.01 degrees (about 1 km); smaller polygons
take precedence on overlaps. Relief uses SRTM15 v2.5.5 at 2 arc minutes. Open ocean
has no land polygon within a 2-degree circular neighborhood. Coastal and
archipelagic water have 1--2 and at least 3 neighboring land polygons,
respectively. A mountainous coastal category has 1--2 neighboring polygons and
local relief of at least 1000 m. Continental land has a containing polygon of at
least $10^6$ km$^2$. Mountainous islands have less than $10^6$ km$^2$ and at least
1000 m of relief within their own polygon. Archipelagic land has at least 3 nearby
land polygons and less than 1000 m of own-polygon relief. Small islands have an
area below 1000 km$^2$ and fewer than 3 nearby polygons. Remaining islands form an
``other island'' class, absent from this test set. Neighbourhood statistics are
sampled at 0.1-degree intervals on the 1-km land raster.

\begin{center}
\url{https://github.com/GenericMappingTools/gshhg-gmt/releases/tag/2.3.7}\\
\url{https://www.star.nesdis.noaa.gov/data/socd3/lsa/gmtdata/earth_relief_02m.grd}
\end{center}

\section{CVRI performance by stratum}
The main table reports every stratum present in the frozen holdout. BSS$_{dev}$
uses the original fixed development climatology (0.0791023). F1 is the harmonic
mean of precision and recall. POD is TP/(TP+FN); FARate (POFD) is FP/(FP+TN);
FARatio is FP/(TP+FP), i.e. one minus precision. Rows marked $\dagger$ have fewer
than 30 records and are descriptive only.
""",
        metric_table(ours),
        r"""\section{Paired comparison with fixed reference systems}
The SHIPS-12 COHC reference is the best statistical--dynamical reference in the
original main table and is kept fixed here, rather than choosing a best reference
separately for each stratum. Deltas are CVRI minus the named reference; positive
values favor CVRI. Intervals use 2,000 paired storm-cluster bootstrap resamples
(seed 42). The WRPS1 comparison uses its 2,892-row shared sample and original
inner-derived threshold; its deltas therefore have different row sets from the
3,004-row native table.
""",
        comparison_table(ours, deltas),
        r"""\section{Yearly performance and all-baseline comparisons}
Annual values use canonical storm years and the same frozen thresholds. The first
table is the native 3,004-row population. The paired table keeps SHIPS-12 COHC and
WRPS1 fixed, as above. The final annual table includes every original model/rule,
with native, WRPS1-shared, USA-30, CMA-30 and CMA-25.27 panels kept separate.
""",
        yearly_cvri_table(metrics),
        yearly_comparison_table(metrics, deltas),
        yearly_reference_table(metrics),
        r"""\section{Annual class-specific BSS and baseline comparisons}
These tables cross each canonical storm year with every nature, geography and
transition class rather than reporting only an annual aggregate. SHIPS-12 COHC
and WRPS1 retain their original probability rules. The WRPS1 column uses its
shared sample. The compact table compares CVRI with LR, LDA, SHIPS-12 OHCD/COHC,
WRPS1 and the RITCF direct classifier. The complete matrix for every RITCF
variant is in \texttt{annual\_class\_bss.csv}. A dagger marks fewer than 30
records; such entries are not population-level estimates.
""",
        annual_class_comparison_table(metrics),
        rf"""\section{{Transition pathways and case audits}}
The non-TS stratum contains {int(non_tropical.n)} rows and {int(non_tropical.n_RI)}
USA-labeled RI events. The non-TS$\rightarrow$TS transition stratum contains
{int(transitions.n)} rows from 99 storms, with {int(transitions.n_RI)} RI events.
Its negative BSS indicates that these early transition periods remain difficult;
the original model does not solve them uniformly. Only two rows describe
land-based non-TS systems becoming ocean TS systems within 24 h, one with RI.
These two cases are shown explicitly rather than summarized as population skill.
Phanfone is an inner-year track audit, not a new test evaluation.
""",
        case_table(geo, raw_wind, predictions, {}),
        noru_reference_comparison(),
        case_reference_comparison(),
        r"""\section{All original comparison anchors}
The following rows reproduce the original shared-sample tables before
stratification. Panel A uses USA-30 labels, panel A\_cma30 uses CMA-30 labels,
and panel B uses CMA-25.27 labels. All later model/rule rows are retained in the
machine-readable output. The shared CMA panels contain no RI events in their
non-TS groups and no rows in the land-non-TS-to-ocean-TS group. Those cases
cannot be scored under the reconstructed CMA panel without recovering additional
CMA best-track entries. The two best-track sources therefore do not provide the
same early-transition coverage.
""",
        all_reference_table(metrics),
        r"""\section{Interpretation}
The frozen model retains useful skill on ocean tropical records and on systems
that have recently re-emerged over water, but its performance is not uniform
across geography or storm phase. Open-ocean records are not interchangeable with
archipelagic water, landfall, or early non-tropical transition records. The
results support full-path evaluation for operational warning, while identifying
early transition forecasting as a remaining weakness. They do not establish that
the model has learned a causal mechanism for land interaction or regeneration.

\section{Artifact guide}
\begin{itemize}
\item \texttt{metrics\_by\_stratum.csv}: every model, rule and stratum.
\item \texttt{annual\_class\_bss.csv}: annual class-specific BSS for all baselines.
\item \texttt{annual\_class\_paired\_bss.csv}: annual class-specific paired contrasts.
\item \texttt{paired\_bss\_differences.csv}: paired bootstrap contrasts.
\item \texttt{cvri\_summary.csv}: the CVRI summary.
\item \texttt{rows\_*.parquet}: row-level audit keys.
\item \texttt{geography\_manifest.json} and \texttt{frozen\_strata/manifest.json}:
source hashes, thresholds and reproduction checks.
\end{itemize}
\end{document}
"""]
    OUT.write_text("\n".join(parts), encoding="utf-8")
    sm_path = P2 / "data/analysis/sm_stratified.tex"
    sm_path.write_text(build_sm(metrics, deltas, geo, raw_wind, predictions),
                       encoding="utf-8")
    main_table_path = P2 / "data/analysis/stratified_main_table.tex"
    main_table_path.write_text(main_strata_table(metrics, deltas), encoding="utf-8")
    manifest = {
        "report": str(OUT.relative_to(P2)),
        "sha256": sha256_file(OUT),
        "metrics": str((EVAL / "metrics_by_stratum.csv").relative_to(P2)),
        "metrics_sha256": sha256_file(EVAL / "metrics_by_stratum.csv"),
        "annual_class_bss_sha256": sha256_file(EVAL / "annual_class_bss.csv"),
        "annual_class_paired_bss_sha256": sha256_file(EVAL / "annual_class_paired_bss.csv"),
        "geography_sha256": sha256_file(ROOT / "row_geography.parquet"),
        "sm_stratified_sha256": sha256_file(sm_path),
        "main_strata_table_sha256": sha256_file(main_table_path),
        "code_path": "scripts/05_eval/make_stratified_report.py",
        "code_sha256": sha256_file(__file__),
    }
    (EVAL / "report_manifest.json").write_text(json.dumps(manifest, indent=2),
                                              encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
