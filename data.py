"""Past-only daily features, forward-return labels, and purged chronological splits."""
import numpy as np
import pandas as pd

FEATURES = ['return_5', 'return_20', 'price_ma50', 'ma20_ma50', 'relative_volume', 'volatility_20']
HORIZON = 20


def load_prices(source):
    df = pd.read_csv(source, dtype={'symbol': str})
    df.columns = df.columns.str.strip().str.lower()
    required = ['date', 'symbol', 'close', 'volume']
    if not set(required).issubset(df.columns):
        raise ValueError('CSV needs date, symbol, close, volume columns.')
    df = df[required].copy()
    df['date'] = pd.to_datetime(df.date, format='%Y-%m-%d', errors='raise')
    df['symbol'] = df.symbol.astype('string').str.strip().str.upper()
    for col in ['close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='raise')
    if df.empty or df.isna().any().any():
        raise ValueError('The input is empty or contains missing values.')
    if (df.symbol == '').any() or not np.isfinite(df[['close', 'volume']]).all().all():
        raise ValueError('Symbols and numeric values must be valid.')
    if (df.close <= 0).any() or (df.volume < 0).any():
        raise ValueError('Close must be positive; volume must be nonnegative.')
    if df.duplicated(['symbol', 'date']).any():
        raise ValueError('Duplicate symbol/date rows are not allowed (symbols ignore case).')
    return df.sort_values(['date', 'symbol']).reset_index(drop=True)


def build_features(prices):
    output = []
    for symbol, group in prices.groupby('symbol', sort=True):
        g = group.sort_values('date').copy()
        past = g.close.shift(1)
        ma20, ma50 = past.rolling(20).mean(), past.rolling(50).mean()
        g['return_5'] = past / g.close.shift(6) - 1
        g['return_20'] = past / g.close.shift(21) - 1
        g['price_ma50'] = past / ma50
        g['ma20_ma50'] = ma20 / ma50
        g['relative_volume'] = g.volume.shift(1) / g.volume.shift(1).rolling(20).mean()
        g['volatility_20'] = g.close.pct_change(fill_method=None).shift(1).rolling(20).std(ddof=0)
        g['forward_return'] = g.close.shift(-HORIZON) / g.close - 1
        g['label_end'] = g.date.shift(-HORIZON)
        g['feature_end'] = g.date.shift(1)
        output.append(g)
    features = pd.concat(output, ignore_index=True)
    # Missing labels are kept for later inference, but never used for evaluation.
    features[FEATURES] = features[FEATURES].replace([np.inf, -np.inf], np.nan)
    features['forward_return'] = features.forward_return.replace([np.inf, -np.inf], np.nan)
    return features.dropna(subset=FEATURES).sort_values(['date', 'symbol']).reset_index(drop=True)


def split_data(features, all_dates, validation_start, test_start):
    val, test = pd.Timestamp(validation_start), pd.Timestamp(test_start)
    if val >= test:
        raise ValueError('Validation must start before test.')
    labeled = features.dropna(subset=['forward_return', 'label_end'])
    dates = pd.DatetimeIndex(all_dates).unique().sort_values()
    train_gap = dates[dates < val][-HORIZON:]
    val_gap = dates[dates < test][-HORIZON:]
    before = labeled[labeled.date < val]
    middle = labeled[(labeled.date >= val) & (labeled.date < test)]
    train = before[(~before.date.isin(train_gap)) & (before.label_end < val)].copy()
    valid = middle[(~middle.date.isin(val_gap)) & (middle.label_end < test)].copy()
    heldout = labeled[labeled.date >= test].copy()
    for name, frame, minimum in [('training', train, 40), ('validation', valid, 10), ('test', heldout, 10)]:
        if len(frame) < minimum:
            raise ValueError(f'Need at least {minimum} {name} rows after warmup and boundary purges; got {len(frame)}.')
    return {'train': train, 'validation': valid, 'test': heldout}, {
        'train_purged_rows': len(before) - len(train),
        'validation_purged_rows': len(middle) - len(valid),
        'unlabeled_rows': len(features) - len(labeled),
    }
