"""Reusable interface for teammates: run_pipeline(prices, config, progress=None)."""
from dataclasses import dataclass, asdict
from io import BytesIO
import json
import zipfile
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from data import FEATURES, HORIZON, build_features, split_data
from model import train_network, predict, make_network


@dataclass
class Config:
    validation_start: str = '2022-01-03'
    test_start: str = '2022-07-01'
    hidden: tuple = (32, 16)
    learning_rate: float = 0.001
    epochs: int = 60
    batch_size: int = 128
    forest_trees: int = 60
    forest_depth: int = 7
    seed: int = 42


def run_pipeline(prices, config=None, progress=None):
    c = config or Config()
    if not 1 <= c.forest_trees <= 300 or not 0 <= c.forest_depth <= 30:
        raise ValueError('Forest requires 1–300 trees and depth 0–30.')
    table = build_features(prices)
    parts, audit = split_data(table, prices.date, c.validation_start, c.test_start)
    train, valid, test = [parts[k] for k in ['train', 'validation', 'test']]
    scaler = StandardScaler().fit(train[FEATURES])
    x_train, x_valid, x_test = [scaler.transform(frame[FEATURES]) for frame in [train, valid, test]]
    y_train, y_valid, y_test = [frame.forward_return.to_numpy() for frame in [train, valid, test]]
    # Baselines are established exclusively from the purged training rows.
    baseline_mean = float(y_train.mean())
    majority_up = bool((y_train > 0).mean() >= 0.5)
    nn, history, best_epoch = train_network(x_train, y_train, x_valid, y_valid,
        hidden=c.hidden, learning_rate=c.learning_rate, epochs=c.epochs,
        batch_size=c.batch_size, seed=c.seed, progress=progress)
    kwargs = dict(n_estimators=c.forest_trees, max_depth=c.forest_depth or None,
                  min_samples_leaf=5, max_features=2, random_state=c.seed, n_jobs=1)
    forest = RandomForestRegressor(**kwargs).fit(train[FEATURES], y_train)
    # Assignment 2 classifier approach, reimplemented in sklearn, not bit-for-bit the JS forest.
    classifier = RandomForestClassifier(**kwargs).fit(train[FEATURES], y_train > 0)
    predictions = {
        'Training-mean baseline': np.full(len(test), baseline_mean),
        'Random forest regressor': forest.predict(test[FEATURES]),
        'Neural network': predict(nn, x_test),
    }
    metrics = []
    for name, values in predictions.items():
        metrics.append({'model': name, 'mae': float(np.mean(np.abs(values - y_test))),
                        'rmse': float(np.sqrt(np.mean((values - y_test) ** 2))),
                        'directional_accuracy': float(np.mean((values > 0) == (y_test > 0)))})
    for name, signs in [('Majority-direction baseline', np.full(len(test), majority_up)),
                        ('Forest classifier (A2 approach)', classifier.predict(test[FEATURES]))]:
        metrics.append({'model': name, 'mae': None, 'rmse': None,
                        'directional_accuracy': float(np.mean(signs == (y_test > 0)))})
    final_date = test.date.max()
    snapshot = test[test.date == final_date].copy()
    values = predict(nn, scaler.transform(snapshot[FEATURES]))
    candidates = pd.DataFrame({
        'symbol': snapshot.symbol.to_numpy(), 'as_of_date': final_date.strftime('%Y-%m-%d'),
        'feature_cutoff_date': snapshot.feature_end.dt.strftime('%Y-%m-%d').to_numpy(),
        'horizon_sessions': HORIZON, 'predicted_return': values,
        'reference_price': snapshot.close.to_numpy(),
        'forest_predicted_return': forest.predict(snapshot[FEATURES]),
    }).sort_values(['predicted_return', 'symbol'], ascending=[False, True]).reset_index(drop=True)
    test_predictions = test[['date', 'symbol', 'forward_return']].copy()
    for name, values in predictions.items():
        test_predictions[name] = values
    normalization = pd.DataFrame({'feature': FEATURES, 'training_mean': scaler.mean_,
                                   'training_std': np.sqrt(scaler.var_), 'scale_used': scaler.scale_})
    ranges = [{'partition': name, 'rows': len(frame), 'start': str(frame.date.min().date()),
               'end': str(frame.date.max().date()), 'latest_label_end': str(frame.label_end.max().date())}
              for name, frame in parts.items()]
    report = {'config': asdict(c), 'features': FEATURES, 'horizon_sessions': HORIZON,
              'source_rows': len(prices), 'stocks': int(prices.symbol.nunique()),
              'source_start': str(prices.date.min().date()), 'source_end': str(prices.date.max().date()),
              'feature_rows': len(table), 'audit': audit, 'splits': ranges,
              'baseline_training_mean_return': baseline_mean, 'baseline_majority_up': majority_up,
              'best_epoch': best_epoch, 'metrics': metrics, 'normalization': normalization.to_dict('records'),
              'snapshot_mode': 'final_labeled_test_date', 'candidate_count': len(candidates)}
    return dict(report=report, candidates=candidates, history=pd.DataFrame(history),
                test_predictions=test_predictions, features=table, normalization=normalization,
                model=nn, scaler=scaler)


def export_bundle(result):
    """Portable outputs plus neural weights; no API key or serialized sklearn pickle."""
    buffer, weights = BytesIO(), BytesIO()
    torch.save(result['model'].state_dict(), weights)
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('report.json', json.dumps(result['report'], indent=2, allow_nan=False))
        for key in ['candidates', 'history', 'test_predictions', 'normalization']:
            z.writestr(key + '.csv', result[key].to_csv(index=False))
        z.writestr('network_weights.pt', weights.getvalue())
    return buffer.getvalue()


def predict_from_bundle(bundle_path, feature_frame):
    """Inference on already constructed FEATURES, in fixed order; no fitting occurs."""
    with zipfile.ZipFile(bundle_path) as z:
        report = json.loads(z.read('report.json'))
        model = make_network(len(FEATURES), report['config']['hidden'])
        model.load_state_dict(torch.load(BytesIO(z.read('network_weights.pt')), map_location='cpu', weights_only=True))
    stats = pd.DataFrame(report['normalization']).set_index('feature').loc[FEATURES]
    x = (feature_frame[FEATURES].to_numpy() - stats.training_mean.to_numpy()) / stats.scale_used.to_numpy()
    if not np.isfinite(x).all():
        raise ValueError('Inference features contain missing or nonfinite values.')
    return predict(model, x)
