# Five-model response prediction reproduction

This standalone package trains RF, MLP, XGBoost, LightGBM and CatBoost from the
prepared data used in the revised manuscript. All five models are trained by
this package, including MLP and CatBoost. No previous model or prediction file
is required. Scope ends at out-of-fold (OOF) predictions: there is no final
overall/scene metric calculation, spectral reconstruction or plotting.

## Installation and execution

The retained experiment environment uses Python 3.10.22. Python 3.10 is
recommended, with the exact package versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python run_experiment.py --check-only
python run_experiment.py
```

`--check-only` verifies data hashes, sample identities, exact stratified splits,
dependency versions and model initialization. It does not fit any model.
Training defaults to 12 CPU threads. Run only one process per output directory.
RF models can occupy substantial disk space; all channel models are saved.
No complete runtime estimate is claimed.

Optional execution:

```bash
python run_experiment.py --models MLP CatBoost
python run_experiment.py --models RF --folds 1
python run_experiment.py --resume
python run_experiment.py --out outputs_another_run
```

Paths are relative to this package, not to the original computer. Partial runs
save fold predictions; the complete OOF file is created only after all ten
folds for a model finish. Resume preserves completed selections and refitted
channels; an interrupted selection or channel fit restarts that unit. Resume
rejects changes to code, configuration, input data or recorded environment.

## Protocol

1. Use the included 318-photo split, stratified by scenes A--E with
   `StratifiedKFold(10, shuffle=True, random_state=42)` on the supplied photo order.
   Photo IDs and scene labels define grouping, not extra model features.
2. In outer fold f, test on fold f, validate on the next fold (10 wraps to 1),
   train on the remaining eight. Keep all 164 patches of each photo together.
3. Fit X/y StandardScaler only on eight training folds. Choose R/G/B counts
   separately using validation standardized response RMSE. RF candidates are
   100/200/400/800; the other models use at most 2000 epochs/rounds with patience
   100 and zero minimum improvement. Ties retain the first best choice.
4. Freeze the requested selections before refitting. Combine training and
   validation photos, refit X/y scalers on these nine folds, initialize new
   models, and train for the selected counts without an outer-test eval_set.
5. Predict the held-out fold and inverse-transform RGB. Do not clip predictions.
   Repeat over ten folds so each photo is tested exactly once.

R/G/B use seeds 42/43/44. MLP uses `(128,128)`, Adam, ReLU, learning rate 0.01,
alpha 0.05 and batch size 256. Its explicit `partial_fit` loop preserves Adam
state and an advancing `numpy.random.RandomState`; library internal early
stopping is disabled. Nine-fold MLP refitting uses the same epoch mechanism.
All fixed model parameters are in `config.json`. Library defaults are tied to
the pinned versions. LightGBM can terminate construction before a requested
count if no valid splits remain; prediction follows its fitted booster.

## Data and output

See `DATA_README.md` for data sources, feature order and sample identifiers.

Each model writes `outputs/<model>/oof_predictions.csv` with 52,152 rows:

| Columns | Meaning |
|---|---|
| sample_id, photo_id, scene, card_type, patch_id | Identity; row order matches the prepared arrays |
| fold | Outer test fold, 1--10 |
| R_true, G_true, B_true | Measured responses in original supplied response units |
| R_pred, G_pred, B_pred | Predicted responses in the same units |
| R_true_std, G_true_std, B_true_std | True responses transformed by that fold's nine-fold y scaler |
| R_pred_std, G_pred_std, B_pred_std | Predicted standardized responses |

Each fold also saves channel models, nine-fold scalers, selected counts and
validation curves. Validation RMSE is used only to select training counts; no
paper aggregate performance tables are computed.

## Provenance and verification limits

The original first-stage archive incorporated previously completed MLP and
CatBoost runs. This public entry point instead trains them from the included
data using the recorded configurations and training behavior.
`reference/paper_selected_counts.csv` records all 150 paper selections for
traceability. It is not read by training, does not supply predictions, and does
not override a newly selected count.

The package has been checked without a full five-model clean rerun, at the
authors' request. Consequently, exact end-to-end numerical equality of this
reorganized entry point has not been empirically established. Dependency,
hardware and numerical execution differences may affect results.

The MLP configuration was specified after inspection of earlier outer-OOF
parameter experiments. This package reproduces the fixed reported experiment;
it does not claim that hyperparameter selection was independent of every prior
outer-test observation. See `reference/provenance.json` for source records.

No software or dataset redistribution license is assumed by this package.
The authors should state reuse terms when publishing the repository.
