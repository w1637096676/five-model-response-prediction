"""Standalone photo-level 10-fold response prediction. No paper metric summaries."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from models import make_model, select_count, refit, predict

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding='utf-8')
    os.replace(temp, path)


def validate_data():
    manifest = read(ROOT / 'data/checksums.json')
    for filename, expected in manifest.items():
        if digest(ROOT / 'data' / filename) != expected:
            raise ValueError(f'Data checksum mismatch: {filename}')
    with np.load(ROOT / 'data/training_data.npz', allow_pickle=False) as z:
        x, y = z['X'], z['y']
    meta = pd.read_csv(ROOT / 'data/sample_metadata.csv', dtype={'card_type': str})
    photos = pd.read_csv(ROOT / 'data/photo_metadata.csv')
    splits = read(ROOT / 'data/outer_splits.json')
    assert x.shape == (52152, 179) and y.shape == (52152, 3)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert meta.sample_id.tolist() == list(range(len(y)))
    assert meta.groupby('photo_id').size().eq(164).all()
    assert meta.groupby(['photo_id', 'card_type']).size().unstack().eq(
        pd.Series({'140': 140, '24': 24})).all().all()
    assert photos.photo_id.is_unique and len(photos) == 318
    assert meta.photo_id.nunique() == 318
    assert set(meta.photo_id) == set(photos.photo_id)
    scene_map = photos.set_index('photo_id').scene
    assert meta.scene.equals(meta.photo_id.map(scene_map).rename('scene'))
    assert photos.groupby('scene').size().to_dict() == {
        'Scene A': 120, 'Scene B': 30, 'Scene C': 102, 'Scene D': 44, 'Scene E': 22}
    skf = StratifiedKFold(10, shuffle=True, random_state=42)
    fold_indices = [te for _, te in skf.split(photos.photo_id, photos.scene)]
    assert len(splits) == 10
    for i, sp in enumerate(splits):
        tr, va, te = map(set, (sp['train'], sp['val'], sp['test']))
        assert sp['fold'] == i + 1
        assert not (tr & va or tr & te or va & te)
        assert tr | va | te == set(photos.photo_id)
        assert te == set(photos.iloc[fold_indices[i]].photo_id)
        assert va == set(photos.iloc[fold_indices[(i + 1) % 10]].photo_id)
        assert te == set(photos.loc[photos.outer_test_fold.eq(i + 1), 'photo_id'])
    assert sorted(p for sp in splits for p in sp['test']) == sorted(photos.photo_id)
    return x, y, meta, photos, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=['RF', 'MLP', 'XGBoost', 'LightGBM', 'CatBoost'])
    parser.add_argument('--folds', nargs='+', type=int, choices=range(1, 11))
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true', help='Validate inputs and initialize models; no fitting.')
    args = parser.parse_args()
    cfg = read(ROOT / 'config.json')
    versions = {name: importlib.metadata.version(name) for name in cfg['versions']}
    if versions != cfg['versions']:
        raise RuntimeError(f'Install requirements.txt. Expected {cfg["versions"]}; found {versions}')
    x, y, meta, photos, splits = validate_data()
    # Initialize all model classes without fitting, including in check-only mode.
    for name in cfg['models']:
        make_model(name, 0, 1, cfg)
    print('Verified: 318 photos, 52152 samples, 179 features; exact paper splits and dependencies.', flush=True)
    if args.check_only:
        return
    out = args.out.resolve()
    signature = {
        'config': digest(ROOT / 'config.json'),
        'data': digest(ROOT / 'data/checksums.json'),
        'code': {f: digest(ROOT / f) for f in ['models.py', 'run_experiment.py']},
        'versions': versions, 'python': sys.version,
    }
    if (out / 'run_manifest.json').exists():
        if not args.resume:
            raise ValueError('Output exists. Use --resume or choose another --out.')
        if read(out / 'run_manifest.json') != signature:
            raise ValueError('Resume requires identical code, data, configuration and environment.')
    elif out.exists() and any(out.iterdir()):
        raise ValueError('Output directory is nonempty without a matching manifest.')
    write(out / 'run_manifest.json', signature)
    ids = meta.photo_id.to_numpy()
    chosen_splits = [sp for sp in splits if args.folds is None or sp['fold'] in args.folds]
    with threadpool_limits(limits=cfg['threads']):
        for name in args.models or list(cfg['models']):
            # Freeze all requested fold/channel choices before any nine-fold refit.
            for sp in chosen_splits:
                folder = out / name / f'fold_{sp["fold"]:02d}'
                folder.mkdir(parents=True, exist_ok=True)
                tm, vm = np.isin(ids, sp['train']), np.isin(ids, sp['val'])
                sx, sy = StandardScaler().fit(x[tm]), StandardScaler().fit(y[tm])
                xt, yt, xv, yv = sx.transform(x[tm]), sy.transform(y[tm]), sx.transform(x[vm]), sy.transform(y[vm])
                for ch, c in enumerate('RGB'):
                    record = folder / f'selection_{c}.json'
                    if record.exists():
                        continue
                    print(f'{name} fold={sp["fold"]} channel={c}: selecting', flush=True)
                    count, history = select_count(name, ch, xt, yt[:, ch], xv, yv[:, ch], cfg)
                    pd.DataFrame(history).to_csv(folder / f'validation_{c}.csv', index=False)
                    write(record, {'selected_count': count, 'seed': cfg['channel_seeds'][ch]})
            for sp in chosen_splits:
                folder = out / name / f'fold_{sp["fold"]:02d}'
                if (folder / 'complete.json').exists():
                    continue
                counts = [read(folder / f'selection_{c}.json')['selected_count'] for c in 'RGB']
                train = sorted(set(sp['train']) | set(sp['val']))
                tm, te = np.isin(ids, train), np.isin(ids, sp['test'])
                sx, sy = StandardScaler().fit(x[tm]), StandardScaler().fit(y[tm])
                xt, yt, xp = sx.transform(x[tm]), sy.transform(y[tm]), sx.transform(x[te])
                predictions = []
                for ch, c in enumerate('RGB'):
                    checkpoint = folder / f'model_{c}.joblib'
                    if checkpoint.exists():
                        model = joblib.load(checkpoint)
                    else:
                        print(f'{name} fold={sp["fold"]} channel={c}: nine-fold refit, count={counts[ch]}', flush=True)
                        model = refit(name, ch, counts[ch], xt, yt[:, ch], cfg)
                        temp = checkpoint.with_suffix('.tmp')
                        joblib.dump(model, temp, compress=3)
                        os.replace(temp, checkpoint)
                    predictions.append(predict(name, model, xp, counts[ch]))
                ps = np.column_stack(predictions)
                assert np.isfinite(ps).all()
                raw, true_std = sy.inverse_transform(ps), sy.transform(y[te])
                frame = meta.loc[te].copy()
                frame['fold'] = sp['fold']
                for ch, c in enumerate('RGB'):
                    for suffix, values in [('true', y[te, ch]), ('pred', raw[:, ch]),
                                           ('true_std', true_std[:, ch]), ('pred_std', ps[:, ch])]:
                        frame[c + '_' + suffix] = values
                frame.to_csv(folder / 'test_predictions.csv', index=False, encoding='utf-8-sig')
                joblib.dump(sx, folder / 'scaler_X.joblib')
                joblib.dump(sy, folder / 'scaler_y.joblib')
                write(folder / 'complete.json', {'fold': sp['fold'], 'selected_counts': counts,
                                                'train_photos': train, 'test_photos': sp['test']})
            completed = [out / name / f'fold_{i:02d}' for i in range(1, 11)]
            if all((d / 'complete.json').exists() for d in completed):
                frame = pd.concat([pd.read_csv(d / 'test_predictions.csv', dtype={'card_type': str},
                                             float_precision='round_trip') for d in completed])
                frame = frame.sort_values('sample_id').reset_index(drop=True)
                assert frame.sample_id.tolist() == list(range(52152))
                frame.to_csv(out / name / 'oof_predictions.csv', index=False, encoding='utf-8-sig')
                print(f'{name}: saved 52152 OOF predictions.', flush=True)
            else:
                print(f'{name}: partial folds saved; complete all 10 for oof_predictions.csv.', flush=True)


if __name__ == '__main__':
    main()
