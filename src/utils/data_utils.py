"""Data utilities for financial trading."""

import pandas as pd
import numpy as np
import yfinance as yf
from typing import Optional, List, Dict, Any
import warnings


def download_stock_data(
    symbol: str,
    start_date: str,
    end_date: str,
    interval: str = "1d"
) -> pd.DataFrame:
    """Download stock data from Yahoo Finance.
    
    Args:
        symbol: Stock symbol (e.g., 'AAPL', 'MSFT')
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
        interval: Data interval ('1d', '1h', etc.)
        
    Returns:
        DataFrame with OHLCV data
    """
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(start=start_date, end=end_date, interval=interval)
        
        if data.empty:
            raise ValueError(f"No data found for symbol {symbol}")
        
        # Rename columns to lowercase
        data.columns = [col.lower() for col in data.columns]
        
        # Ensure required columns exist
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        if not all(col in data.columns for col in required_columns):
            raise ValueError(f"Missing required columns: {required_columns}")
        
        return data[required_columns]
        
    except Exception as e:
        warnings.warn(f"Failed to download data for {symbol}: {e}")
        return generate_sample_data(1000)


def generate_sample_data(n_periods: int = 1000) -> pd.DataFrame:
    """Generate sample financial data for testing.
    
    Args:
        n_periods: Number of time periods to generate
        
    Returns:
        DataFrame with OHLCV data
    """
    np.random.seed(42)
    
    # Generate price data with trend and volatility
    returns = np.random.normal(0.0005, 0.02, n_periods)
    prices = 100 * np.exp(np.cumsum(returns))
    
    # Generate OHLCV data
    data = []
    for i, price in enumerate(prices):
        # Generate realistic OHLC from close price
        volatility = np.random.uniform(0.01, 0.03)
        high = price * (1 + volatility)
        low = price * (1 - volatility)
        open_price = prices[i-1] if i > 0 else price
        
        # Generate volume
        volume = np.random.uniform(1000000, 5000000)
        
        data.append({
            'open': open_price,
            'high': high,
            'low': low,
            'close': price,
            'volume': volume
        })
    
    return pd.DataFrame(data)


def add_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators to price data.
    
    Args:
        data: DataFrame with OHLCV data
        
    Returns:
        DataFrame with additional technical indicators
    """
    df = data.copy()
    
    # Simple Moving Averages
    df['sma_5'] = df['close'].rolling(window=5).mean()
    df['sma_20'] = df['close'].rolling(window=20).mean()
    df['sma_50'] = df['close'].rolling(window=50).mean()
    
    # Exponential Moving Averages
    df['ema_12'] = df['close'].ewm(span=12).mean()
    df['ema_26'] = df['close'].ewm(span=26).mean()
    
    # MACD
    df['macd'] = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_histogram'] = df['macd'] - df['macd_signal']
    
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    df['bb_middle'] = df['close'].rolling(window=20).mean()
    bb_std = df['close'].rolling(window=20).std()
    df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
    df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
    
    # Volume indicators
    df['volume_sma'] = df['volume'].rolling(window=20).mean()
    df['volume_ratio'] = df['volume'] / df['volume_sma']
    
    # Price change indicators
    df['price_change'] = df['close'].pct_change()
    df['volatility'] = df['price_change'].rolling(window=20).std()
    
    # Momentum indicators
    df['momentum'] = df['close'] / df['close'].shift(10) - 1
    df['roc'] = df['close'].pct_change(periods=10)
    
    # Fill NaN values
    df.bfill(inplace=True)
    df.ffill(inplace=True)
    
    return df


def normalize_data(data: pd.DataFrame, method: str = 'minmax') -> pd.DataFrame:
    """Normalize data using specified method.
    
    Args:
        data: DataFrame to normalize
        method: Normalization method ('minmax', 'zscore', 'robust')
        
    Returns:
        Normalized DataFrame
    """
    df = data.copy()
    
    if method == 'minmax':
        # Min-max normalization to [0, 1]
        for column in df.columns:
            min_val = df[column].min()
            max_val = df[column].max()
            if max_val != min_val:
                df[column] = (df[column] - min_val) / (max_val - min_val)
    
    elif method == 'zscore':
        # Z-score normalization
        for column in df.columns:
            mean_val = df[column].mean()
            std_val = df[column].std()
            if std_val != 0:
                df[column] = (df[column] - mean_val) / std_val
    
    elif method == 'robust':
        # Robust normalization using median and IQR
        for column in df.columns:
            median_val = df[column].median()
            q75 = df[column].quantile(0.75)
            q25 = df[column].quantile(0.25)
            iqr = q75 - q25
            if iqr != 0:
                df[column] = (df[column] - median_val) / iqr
    
    return df


def create_features(data: pd.DataFrame, lookback: int = 20) -> np.ndarray:
    """Create feature matrix for ML models.
    
    Args:
        data: DataFrame with price and technical data
        lookback: Number of historical periods to include
        
    Returns:
        Feature matrix of shape (n_samples, lookback, n_features)
    """
    # Select numeric columns
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    feature_data = data[numeric_cols].values
    
    # Create sliding window features
    features = []
    for i in range(lookback, len(feature_data)):
        window = feature_data[i-lookback:i]
        features.append(window)
    
    return np.array(features)


def split_data(data: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15) -> Dict[str, pd.DataFrame]:
    """Split data into train, validation, and test sets.
    
    Args:
        data: DataFrame to split
        train_ratio: Ratio of data for training
        val_ratio: Ratio of data for validation
        
    Returns:
        Dictionary with train, val, test DataFrames
    """
    n_samples = len(data)
    train_end = int(n_samples * train_ratio)
    val_end = int(n_samples * (train_ratio + val_ratio))
    
    return {
        'train': data.iloc[:train_end],
        'val': data.iloc[train_end:val_end],
        'test': data.iloc[val_end:]
    }


def save_data(data: pd.DataFrame, filepath: str, format: str = 'csv') -> None:
    """Save data to file.
    
    Args:
        data: DataFrame to save
        filepath: Path to save file
        format: File format ('csv', 'parquet', 'json')
    """
    if format == 'csv':
        data.to_csv(filepath, index=False)
    elif format == 'parquet':
        data.to_parquet(filepath, index=False)
    elif format == 'json':
        data.to_json(filepath, orient='records', indent=2)
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_data(filepath: str, format: str = 'csv') -> pd.DataFrame:
    """Load data from file.
    
    Args:
        filepath: Path to data file
        format: File format ('csv', 'parquet', 'json')
        
    Returns:
        Loaded DataFrame
    """
    if format == 'csv':
        return pd.read_csv(filepath)
    elif format == 'parquet':
        return pd.read_parquet(filepath)
    elif format == 'json':
        return pd.read_json(filepath, orient='records')
    else:
        raise ValueError(f"Unsupported format: {format}")
