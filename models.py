"""Training behavior preserved from the paper's recorded experiments."""
import numpy as np


def make_model(name, channel, count, cfg, selecting=False):
    p = dict(cfg['models'][name])
    seed = cfg['channel_seeds'][channel]
    if name == 'MLP':
        from sklearn.neural_network import MLPRegressor
        p['hidden_layer_sizes'] = tuple(p['hidden_layer_sizes'])
        p['random_state'] = np.random.RandomState(seed)
        return MLPRegressor(**p)
    if name == 'CatBoost':
        from catboost import CatBoostRegressor
        p.update(iterations=int(count), random_seed=seed,
                 thread_count=cfg['threads'])
        if selecting:
            p.update(eval_metric='RMSE', early_stopping_rounds=cfg['patience'])
        return CatBoostRegressor(**p)
    p.update(n_estimators=int(count), random_state=seed, n_jobs=cfg['threads'])
    if name == 'RF':
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**p)
    if name == 'XGBoost':
        from xgboost import XGBRegressor
        if selecting:
            p['early_stopping_rounds'] = cfg['patience']
        return XGBRegressor(**p)
    from lightgbm import LGBMRegressor
    return LGBMRegressor(**p)


def rmse(y, prediction):
    score = float(np.sqrt(np.mean((y - prediction) ** 2)))
    if not np.isfinite(score):
        raise ValueError('Non-finite validation RMSE.')
    return score


def select_count(name, channel, xt, yt, xv, yv, cfg):
    """Return count and validation history; never receives outer test data."""
    history = []
    if name == 'RF':
        best_score, selected = float('inf'), None
        for count in cfg['rf_trees']:
            model = make_model(name, channel, count, cfg)
            model.fit(xt, yt)
            score = rmse(yv, model.predict(xv))
            history.append({'count': count, 'val_rmse': score})
            if score < best_score:
                best_score, selected = score, count
        return selected, history
    model = make_model(name, channel, cfg['max_rounds'], cfg, selecting=True)
    if name == 'MLP':
        best_score, selected, stale = float('inf'), None, 0
        for epoch in range(1, cfg['max_rounds'] + 1):
            model.partial_fit(xt, yt)
            score = rmse(yv, model.predict(xv))
            history.append({'count': epoch, 'val_rmse': score,
                            'training_loss': float(model.loss_)})
            if score < best_score:
                best_score, selected, stale = score, epoch, 0
            else:
                stale += 1
            if stale >= cfg['patience']:
                break
        if selected is None:
            raise ValueError('No finite MLP validation result.')
    elif name == 'XGBoost':
        model.fit(xt, yt, eval_set=[(xv, yv)], verbose=False)
        curve = model.evals_result()['validation_0']['rmse']
        selected = int(model.best_iteration) + 1
        history = [{'count': i + 1, 'val_rmse': float(v)} for i, v in enumerate(curve)]
    elif name == 'LightGBM':
        from lightgbm import early_stopping, log_evaluation
        model.fit(xt, yt, eval_set=[(xv, yv)], eval_metric='rmse',
                  callbacks=[early_stopping(cfg['patience'], first_metric_only=True,
                                            verbose=False, min_delta=0.0),
                             log_evaluation(0)])
        curve = model.evals_result_['valid_0']['rmse']
        selected = int(model.best_iteration_)
        if selected <= 0:
            selected = int(np.argmin(curve)) + 1
        history = [{'count': i + 1, 'val_rmse': float(v)} for i, v in enumerate(curve)]
    else:
        model.fit(xt, yt, eval_set=(xv, yv), use_best_model=True, verbose=False)
        curve = model.get_evals_result()['validation']['RMSE']
        selected = int(model.get_best_iteration()) + 1
        history = [{'count': i + 1, 'val_rmse': float(v)} for i, v in enumerate(curve)]
    return int(selected), history


def refit(name, channel, count, x, y, cfg):
    model = make_model(name, channel, count, cfg)
    if name == 'MLP':
        # Repeated partial_fit preserves Adam and the advancing shuffle RNG.
        for _ in range(count):
            model.partial_fit(x, y)
    elif name == 'CatBoost':
        model.fit(x, y, use_best_model=False, verbose=False)
    else:
        model.fit(x, y)
    return model


def predict(name, model, x, count):
    if name == 'XGBoost':
        return model.predict(x, iteration_range=(0, int(count)))
    if name == 'LightGBM':
        return model.predict(x, num_iteration=int(count))
    if name == 'CatBoost':
        return model.predict(x, ntree_end=int(count))
    return model.predict(x)
