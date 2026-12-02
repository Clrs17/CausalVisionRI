# CausalVisionRI 1.1.0 revision

This update accompanies *Causal constraints from observations improve tropical cyclone rapid intensification forecasts*. It preserves the original holdout protocol, predictions, checkpoints and valid metric values. The article and supplementary manuscript are distributed separately and are not part of this code or data release.

## Scope

- Adds frozen storm-phase, geography, transition and yearly evaluations, plus Surigae (2021), Rai (2021) and Noru (2022) case audits.
- Updates the architecture schematic to use the same three encoding-module names as the text, with larger labels and a layout audit.
- Distinguishes the unclipped USA-wind difference used for RI verification, `DV24_raw`, from the clipped auxiliary regression target, `DV24`.
- Reports POD, FARatio, precision, F1 and CSI as undefined (`NaN` in tables and `--` in LaTeX) when their denominators are zero. FARate and BSS are unchanged. If RI is present but no alert is issued, POD, F1 and CSI remain zero by definition.
- Documents that SHIPS-12 uses the WRPS1 predictor set and that WRPS1 is scored on the COHC feature table.
- Distinguishes best-validation-loss RITCF checkpoints in main Fig. 5 from best-AUC checkpoints in Supplementary Figs. S3–S4.

No original prediction, threshold, causal graph, effect estimate or fitted baseline is replaced by this update.

## Code changes

| File | Purpose |
|---|---|
| `src/wpac_warning/evaluate.py` | Return undefined ratios instead of using zero as a placeholder when the denominator is zero |
| `scripts/05_eval/evaluate_frozen_strata.py` | Evaluate all strata from frozen predictions; applies the same undefined-F1 rule |
| `scripts/05_eval/make_stratified_report.py` | Generate the stratified report, Tables S11–S16, and the case-reference audit |
| `scripts/05_eval/make_sm_tables.py` | Updated captions and release-relative source paths for Tables S1–S9 |
| `scripts/07_figures/make_fig2_architecture.py` | Updated module names, typography and layout checks |
| `scripts/07_figures/make_transition_case_figure.py` | Case TBB and prediction panels with `DV24_raw` labels |
| `scripts/03_assets/build_row_geography.py` | Rebuild geography covariates from the original track, GSHHG coastline and SRTM15 relief |
| `tests/test_release.py` | Add zero-denominator metric tests without changing the original release checks |

## Data changes

`record3_revision.zip` contains the derived stratified outputs, geography and transition tables, reference-case audits, updated architecture and case artwork, generated LaTeX tables, and provenance manifests. It contains no article source, raw ERA5/GLORYS12V1/IBTrACS/HURSAT-B1 fields, deep-learning weights, or the large RITCF caches.

The published `record1_core.zip` and `record2_ritcf_recon.zip` are unchanged. Their published MD5 checksums are:

```text
c165461069cdfbd8e65717eea43ac8ea  record1_core.zip
27bc87b1d21db650b908a2dede392e0c  record2_ritcf_recon.zip
```

The `data/analysis/population_review/` outputs are derived from the original frozen predictions. The case intensity differences use `VMAX` in the released phase-1 panel and are not the clipped auxiliary target.

## Apply and verify

Apply the GitHub update to the release root, then extract the data packages in this order:

```bash
unzip /path/to/record1_core.zip
unzip /path/to/record2_ritcf_recon.zip
unzip /path/to/record3_revision.zip
sha256sum -c DATA_MANIFEST_record1_core.sha256
sha256sum -c DATA_MANIFEST_record2_ritcf_recon.sha256
sha256sum -c DATA_MANIFEST_record3_revision.sha256
python -m pytest tests/ -q
python scripts/05_eval/make_sm_tables.py
python scripts/05_eval/make_stratified_report.py
python scripts/07_figures/make_fig2_architecture.py
```

The release tests include the original protocol and prediction checks plus the zero-denominator tests. The table generators use only CPU and do not train or infer a model. To recompute all stratified bootstrap contrasts rather than use the released tables, run `python scripts/05_eval/evaluate_frozen_strata.py --n-boot 2000` before `make_stratified_report.py`.

The case artwork is included, so no satellite frame store is required to inspect it or to verify the numeric case audit. Regenerating `make_transition_case_figure.py` additionally requires the quality-controlled frame store under `data/global_hursat/frames_qc/`, which remains outside the release. Rebuilding `build_row_geography.py` requires the original IBTrACS file, GSHHG shapefile and SRTM15 relief grid; their public source links are in the script and the supplementary geography note.

## Citation and metadata

Takeshi Horinouchi is the fourth author; Shoujuan Shu is the corresponding author at the end of the author list. The citation file and release metadata use the new article title and this order. The Zenodo concept record is `10.5281/zenodo.23768441`. If a new version is published, Zenodo assigns its version-specific DOI; the concept DOI remains the stable link to the latest version. No online repository or record is modified by preparing these files.
