# Standard library imports
import argparse
import asyncio
import collections
import copy
import functools
import gc
import glob
import inspect
import json
import logging
import math
import os
import pickle
import random
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
import weakref
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
from threading import Lock, Thread
from typing import Any, Dict, List, Optional, Tuple, Union

# Third-party imports
import aiohttp
import ccxt
import numpy as np
import pandas as pd
import psutil
import requests
import tensorflow as tf
import win32file
from dotenv import load_dotenv
from filelock import FileLock
from pybit.unified_trading import HTTP
from requests.adapters import HTTPAdapter, Retry
from scipy.stats import linregress
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import shuffle

# Local imports
import df_fix
from Indi.cvd_price_smoother_lib.cvd_price_smoother import compute_cvd_price_smooth
from Indi.dnlf_bands.dnlf_bands import main as dnlf_main
from Indi.dtrts_v2_osc.dtrts_v2_osc import dtrts_v2
from Indi.oryn_bands.oryn_bands import oryn_bands
from backtest.enhanced_paper_trader import EnhancedPaperTrader
from crash_monitor import CrashMonitor
from enhanced_trade_tracking import EnhancedTradeTracking
from hft_trading_system import HFTTradingSystem
from hmmlearn import hmm
from json_utils import safe_json_load
from position_metadata import (delete_position_metadata, load_position_metadata,
                               save_position_metadata, update_position_metadata)
from position_metadata_manager import PositionMetadataManager
from show_metrics import show_metrics, show_today_metrics as external_show_metrics
from signal_processor import process_signal, process_signals
from signal_utils import ensure_signal_dict
from signal_validator import validate_signal, wrap_numeric_signal
from trade_history_loader import load_trade_history
from trade_history_manager import TradeHistoryManager
from utils.trade_quality import calculate_market_volatility, prepare_enhanced_params

# Load environment variables
load_dotenv()

# Configure pandas
pd.set_option('mode.data_manager', 'array')
pd.set_option('mode.chained_assignment', None)

# Configure logging
logger = logging.getLogger("HyperliquidTrader")
logger.setLevel(logging.INFO)

if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    logger.addHandler(ch)

# Thread-safe locks
symbol_lock = threading.Lock()
signal_lock = threading.Lock()

# Global variables
symbol_warning_count = {}
MAX_SYMBOL_WARNINGS = 1

# Initialize HFT system
logger.info("Starting script initialization")
hft_system = HFTTradingSystem()

class NumpyEncoder(json.JSONEncoder):
    """Special json encoder for numpy types and datetime objects"""
    def default(self, obj):
        if isinstance(obj, (datetime, datetime.date, datetime.time)):
            return obj.isoformat()
        elif isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                           np.int16, np.int32, np.int64, np.uint8,
                           np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.bool_,)):
            return bool(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        elif isinstance(obj, (set,)):
            return list(obj)
        return json.JSONEncoder.default(self, obj)

    @staticmethod
    def json_dumps(data):
        return json.dumps(data, cls=NumpyEncoder)

logger.info("All imports completed successfully")

class RateLimiter:
    def __init__(self, max_requests=10, time_window=1, timeout=None):
        self.max_requests = max_requests
        self.time_window = time_window  # in seconds
        self.timeout = timeout  # optional timeout to prevent indefinite blocking
        self.requests = deque()
        self.lock = threading.Lock()
        
        # Instrumentation counters
        self.rate_limit_hits = 0
        self.total_sleep_time = 0.0

    def __enter__(self):
        start_time = time.monotonic()
        
        while True:
            sleep_time = 0.0
            
            with self.lock:
                now = time.monotonic()
                
                # Check timeout if specified
                if self.timeout and (now - start_time) >= self.timeout:
                    raise TimeoutError(f"RateLimiter timeout after {self.timeout}s")
                
                # Remove old requests outside the time window
                while self.requests and self.requests[0] < (now - self.time_window):
                    self.requests.popleft()

                if len(self.requests) < self.max_requests:
                    # Add current request and proceed
                    self.requests.append(now)
                    return self

                # Calculate sleep time before retrying
                sleep_time = max(0.0, self.requests[0] - (now - self.time_window))
                
                # Increment instrumentation counters
                self.rate_limit_hits += 1

            # Sleep OUTSIDE the lock to prevent deadlocks
            if sleep_time > 0:
                logger.debug("Rate limit hit, sleeping for %.3fs", sleep_time)
                time.sleep(sleep_time)
                self.total_sleep_time += sleep_time
            else:
                # Minimal sleep to prevent busy waiting
                time.sleep(0.001)
                self.total_sleep_time += 0.001

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass
    
    def get_stats(self):
        """Return instrumentation statistics."""
        with self.lock:
            return {
                'rate_limit_hits': self.rate_limit_hits,
                'total_sleep_time': self.total_sleep_time,
                'current_requests': len(self.requests)
            }

class HyperliquidClient:
    def __init__(self, wallet_address: str, private_key: str, **kwargs):
        """Initialize Hyperliquid client with API agent wallet credentials."""
        import logging
        import time
        import requests
        import ccxt
        import os
        
        self.logger = logging.getLogger("HyperliquidClient")
        
        # CRITICAL CHANGE: Use API agent wallet instead of main wallet
        try:
            from eth_account import Account
            
            # Load API agent wallet from environment
            api_private_key = os.getenv('HYPERLIQUID_API_PRIVATE_KEY')
            if not api_private_key:
                raise ValueError("HYPERLIQUID_API_PRIVATE_KEY not found in .env file - required for trading!")
            
            # Create API agent wallet for signing
            self.wallet_account = Account.from_key(api_private_key)
            api_wallet_address = self.wallet_account.address
            
            # Store main wallet info for account queries
            main_wallet = Account.from_key(private_key)
            main_wallet_address = main_wallet.address
            
            # Log wallet setup
            self.logger.info(f"Main wallet (for account queries): {main_wallet_address}")
            self.logger.info(f"API agent wallet (for signing): {api_wallet_address}")
            
            # Verify main wallet matches provided address
            if wallet_address.lower() != main_wallet_address.lower():
                self.logger.warning(f"Main wallet address mismatch! Using derived: {main_wallet_address}")
            
            # Use main wallet address for account queries, API wallet for signing
            self.wallet_address = main_wallet_address
            self.api_wallet_address = api_wallet_address
            
        except Exception as e:
            self.logger.error(f"Error setting up wallets: {e}")
            # Fallback to old behavior if API wallet setup fails
            wallet = Account.from_key(private_key)
            self.wallet_account = wallet
            self.wallet_address = wallet.address
            self.api_wallet_address = self.wallet_address
        
        # Store private keys
        self.private_key = private_key
        self.api_private_key = api_private_key if 'api_private_key' in locals() else private_key
        
        self.config = {
            "walletAddress": self.wallet_address,  # Main wallet for account queries
            "private_key": private_key,
            "enableRateLimit": True,
            "options": {
                "defaultType": "swap",
                "adjustForTimeDifference": True,
            },
            "urls": {
                "api": {
                    "public": "https://api.hyperliquid.xyz",
                    "private": "https://api.hyperliquid.xyz",
                }
            }
        }
        
        self.base_url = "https://api.hyperliquid.xyz"
        
        # Initialize CCXT client with main wallet config
        try:
            self.client = ccxt.hyperliquid(self.config)
            self.client.timeout = 30000
            self.logger.info(f"CCXT client initialized with main wallet: {self.wallet_address}")
        except Exception as e:
            self.logger.error(f"Error initializing CCXT client: {e}")
            self.client = None
        
        # Initialize requests session
        self.session = requests.Session()
        self.session.headers.update({
            'Content-Type': 'application/json',
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

        # OFFICIAL SDK ADDITIONS: Asset metadata caching
        self.meta_info = None
        self.name_to_asset = {}
        self.asset_to_sz_decimals = {}
        self.asset_meta = {}
        
        # Symbol cache (existing)
        self._symbol_cache = {}
        self._last_meta_refresh = 0
        self._meta_refresh_interval = 3600  # 1 hour
        
        # Enhanced rate limiting (existing)
        self.last_request_time = {}
        self.REQUEST_INTERVAL = 1.0
        self.retry_counts = {}
        self.BACKOFF_FACTOR = 3
        self.MAX_RETRY_DELAY = 60
        self.MAX_RETRIES = 5

        # CRITICAL: Initialize meta info and asset mappings on startup
        try:
            self.logger.info("Loading Hyperliquid meta info and asset mappings...")
            self.get_meta_info()
            self.logger.info(f"Loaded {len(self.meta_info)} assets with mappings")
            
            # Initialize symbol cache with new meta info
            self._refresh_symbol_cache()
            self.logger.info(f"Symbol cache initialized with {len(self._symbol_cache)} symbols")
            
            # Log available target symbols
            target_symbols = ['SOL', 'BNB', 'XRP', 'SUI', 'BTC', 'ETH']
            for target in target_symbols:
                asset_index = self.name_to_asset.get(target)
                if asset_index is not None:
                    sz_decimals = self.asset_to_sz_decimals.get(asset_index, 'unknown')
                    self.logger.info(f"{target}: asset_index={asset_index}, sz_decimals={sz_decimals}")
                else:
                    self.logger.warning(f"{target} not found in asset mappings")
                    
        except Exception as e:
            self.logger.error(f"Error initializing meta info: {e}")

        self.logger.info(f"Initialized Hyperliquid client (LIVE TRADING)")
        self.logger.info(f"Main wallet: {self.wallet_address}")
        self.logger.info(f"API agent wallet: {self.api_wallet_address}")
        self.logger.warning("LIVE TRADING MODE - Real funds at risk!")

    def _refresh_symbol_cache(self):
        """Refresh the symbol cache from Hyperliquid meta endpoint."""
        try:
            # Get meta info from Hyperliquid
            response = self._make_request("POST", "/info", data={"type": "meta"})
            if response and 'universe' in response:
                self._symbol_cache.clear()
                
                for asset in response['universe']:
                    symbol = asset.get('name', '')
                    if symbol:
                        # Store both the original symbol and common variations
                        self._symbol_cache[symbol] = symbol
                        
                        # Add common variations for easier lookup
                        if symbol.endswith('-USD'):
                            base = symbol.replace('-USD', '')
                            self._symbol_cache[base] = symbol
                            self._symbol_cache[f"{base}USDT"] = symbol
                        
                self._last_meta_refresh = time.time()
                self.logger.info(f"Refreshed symbol cache with {len(self._symbol_cache)} symbols")
                
                # Debug: Log first 20 symbols
                symbols_list = list(self._symbol_cache.keys())[:20]
                self.logger.debug(f"Sample symbols: {symbols_list}")
                
            else:
                self.logger.error("Failed to get meta info from Hyperliquid")
                
        except Exception as e:
            self.logger.error(f"Error refreshing symbol cache: {e}")

    def debug_available_symbols(self):
        """Debug method to check what symbols are available on Hyperliquid."""
        try:
            # Get meta info from Hyperliquid
            response = self._make_request("POST", "/info", data={"type": "meta"})
            if response and 'universe' in response:
                available_symbols = []
                for asset in response['universe']:
                    symbol = asset.get('name', '')
                    if symbol:
                        available_symbols.append(symbol)
                
                self.logger.info(f"All available Hyperliquid symbols: {available_symbols}")
                
                # Check specifically for our target symbols
                target_symbols = ['SOL', 'BNB', 'XRP', 'SUI', 'BTC', 'ETH']
                for target in target_symbols:
                    found = [s for s in available_symbols if target in s.upper()]
                    self.logger.info(f"{target} matches: {found}")
                    
                return available_symbols
        except Exception as e:
            self.logger.error(f"Error checking available symbols: {e}")
            return []

    def _wait_for_rate_limit(self, endpoint):
        """Wait for rate limit with appropriate delays for different endpoints"""
        import time
        
        current_time = time.time()
        
        # Increased delays to avoid 429 errors
        delays = {
            "/info": 2.5,        # Main info endpoint (tickers, balance, positions)
            "/exchange": 1.5,    # Trading endpoint
            "default": 2.0       # Default delay
        }
        
        delay = delays.get(endpoint, delays["default"])
        
        if hasattr(self, '_last_request_time'):
            time_since_last = current_time - self._last_request_time
            if time_since_last < delay:
                sleep_time = delay - time_since_last
                time.sleep(sleep_time)
        
        self._last_request_time = time.time()

    def resolve_symbol(self, symbol: str) -> Optional[str]:
        """Resolve a trading symbol to Hyperliquid format."""
        if not symbol or not isinstance(symbol, str):
            return None
            
        # Clean up the symbol - remove common suffixes but preserve original for direct lookup
        original_symbol = symbol.upper().strip()
        clean_symbol = original_symbol.replace("USDT", "").replace("-PERP", "").replace("-SPOT", "").strip()
        
        # ADDITIONAL FIX: Also remove -USD for cache lookup (handles SOL-USD -> SOL)
        cache_lookup_symbol = clean_symbol.replace("-USD", "").strip()
        
        # Debug logging
        self.logger.info(f"resolve_symbol: input={symbol}, original={original_symbol}, clean={clean_symbol}, cache_lookup={cache_lookup_symbol}")
        
        # Try refreshing cache if it's empty or old
        if not self._symbol_cache or time.time() - self._last_meta_refresh > self._meta_refresh_interval:
            self.logger.info("Refreshing symbol cache...")
            self._refresh_symbol_cache()
            
        self.logger.info(f"Symbol cache has {len(self._symbol_cache)} symbols")
        
        result = None
        
        # Try exact match first (for symbols already in correct format)
        if original_symbol in self._symbol_cache:
            result = self._symbol_cache[original_symbol]
            self.logger.info(f"Found exact match: {original_symbol} -> {result}")
        
        # Try cache lookup symbol (handles SOL-USD -> SOL lookup)
        elif cache_lookup_symbol and cache_lookup_symbol in self._symbol_cache:
            result = self._symbol_cache[cache_lookup_symbol]
            self.logger.info(f"Found cache lookup match: {cache_lookup_symbol} -> {result}")
        
        # For Hyperliquid perps, try clean symbol lookups
        elif clean_symbol:
            # Try clean symbol (BTC, ETH, etc.)
            if clean_symbol in self._symbol_cache:
                result = self._symbol_cache[clean_symbol]
                self.logger.info(f"Found clean symbol match: {clean_symbol} -> {result}")
            
            # Try with -USD suffix first (Hyperliquid perp format: BTC -> BTC-USD)
            elif f"{clean_symbol}-USD" in self._symbol_cache:
                result = self._symbol_cache[f"{clean_symbol}-USD"]
                self.logger.debug(f"Found USD format: {clean_symbol}-USD -> {result}")
                
            # Try with USDT suffix (spot format: BTC -> BTCUSDT)
            elif f"{clean_symbol}USDT" in self._symbol_cache:
                result = self._symbol_cache[f"{clean_symbol}USDT"]
                self.logger.debug(f"Found USDT format: {clean_symbol}USDT -> {result}")
                
            # Try looking through cache for partial matches
            else:
                for cached_symbol in self._symbol_cache:
                    if cached_symbol.startswith(clean_symbol):
                        result = self._symbol_cache[cached_symbol]
                        self.logger.debug(f"Found partial match: {cached_symbol} -> {result}")
                        break
        
        if result:
            # ONLY convert to Hyperliquid format at the very end
            if not result.endswith('-USD') and not result.endswith('USDT'):
                result = f"{result}-USD"
                self.logger.info(f"Converted to Hyperliquid format: {symbol} -> {result}")
            return result
        
        self.logger.warning(f"Symbol {symbol} -> {clean_symbol} not found. Cache keys: {list(self._symbol_cache.keys())[:20]}")
        return None

    def _handle_rate_limit_error(self, cache_key: str, attempt: int) -> float:
        """Handle rate limit errors with exponential backoff."""
        base_delay = 2.0  # Start with 2 seconds
        backoff_delay = base_delay * (self.BACKOFF_FACTOR ** attempt)
        actual_delay = min(backoff_delay, self.MAX_RETRY_DELAY)
        
        self.retry_counts[cache_key] = self.retry_counts.get(cache_key, 0) + 1
        self.logger.warning(f"Rate limited on {cache_key}, attempt {attempt+1}, waiting {actual_delay}s")
        
        return actual_delay

    def get_kline_direct(self, symbol: str, interval: str, limit: int = 100) -> Dict[str, Any]:
        """
        Fetch candlestick (kline) data from Hyperliquid's /info endpoint.

        Args:
            symbol: e.g., "BTC-USDT" or "BTCUSDT" 
            interval: e.g., "1m", "5m", "1h"
            limit: ignored for candleSnapshot (Hyperliquid returns default batch)

        Returns:
            {"result": {"list": [...]}} or empty structure on failure
        """
        cache_key = f"{symbol}_{interval}"

        # Convert interval mapping to Hyperliquid format
        interval_map = {
            '1': '1m', '3': '3m', '5': '5m', '15': '15m', '30': '30m',
            '60': '1h', '240': '4h', '1440': '1d',
            '1m': '1m', '3m': '3m', '5m': '5m', '15m': '15m', '30m': '30m',
            '1h': '1h', '4h': '4h', '1d': '1d', '1w': '1w'
        }
        
        # Convert interval to correct format
        interval_val = interval_map.get(str(interval).lower(), '1m')

        # Clean symbol - Hyperliquid uses simple coin names like "BTC", "ETH"
        clean_symbol = symbol.upper()
        # Remove common suffixes
        for suffix in ['-USDT', 'USDT', '-PERP', 'PERP', '-USD', 'USD']:
            clean_symbol = clean_symbol.replace(suffix, '')

        # FIXED: Calculate proper timestamps (past dates, not future)
        import time
        end_time = int(time.time() * 1000)  # Current time in milliseconds
        start_time = end_time - (7 * 24 * 60 * 60 * 1000)  # 7 days ago (reduced from 30 days)

        # Hyperliquid API format - simplified payload
        payload = {
            "type": "candleSnapshot",
            "req": {
                "coin": clean_symbol,
                "interval": interval_val,
                "startTime": start_time,
                "endTime": end_time
            }
        }

        for attempt in range(self.MAX_RETRIES):
            try:
                # Enhanced rate limiting
                self._wait_for_rate_limit(cache_key)

                self.logger.debug(f"Attempt {attempt+1}: Fetching {clean_symbol} {interval_val}")
                self.logger.debug(f"Timestamps: start={start_time}, end={end_time}")
                
                resp = self.session.post(
                    "https://api.hyperliquid.xyz/info",
                    json=payload,
                    headers={"Content-Type": "application/json"},
                    timeout=30  # Increased timeout
                )
                
                # Log response details
                self.logger.debug(f"Response status: {resp.status_code}")
                
                resp.raise_for_status()
                data = resp.json()

                # Process Hyperliquid candle data format
                candles = []
                
                if isinstance(data, list):
                    # Direct list response - each item is a candle
                    candles = self._parse_hyperliquid_candles(data)
                elif isinstance(data, dict):
                    if "error" in data:
                        msg = data["error"].get("message", str(data["error"])) if isinstance(data["error"], dict) else str(data["error"])
                        raise ValueError(f"API error: {msg}")
                    
                    # Handle various response formats
                    if "data" in data:
                        candles = self._parse_hyperliquid_candles(data["data"])
                    elif "result" in data:
                        candles = self._parse_hyperliquid_candles(data["result"])
                    else:
                        # Assume the data itself is the candle data
                        candles = self._parse_hyperliquid_candles([data] if not isinstance(data, list) else data)
                else:
                    raise ValueError(f"Unexpected response type: {type(data)}")

                # Reset retry count on success
                if cache_key in self.retry_counts:
                    del self.retry_counts[cache_key]

                self.logger.debug(f"Successfully fetched {len(candles)} candles for {clean_symbol}")
                return {"result": {"list": candles}}

            except requests.exceptions.HTTPError as e:
                status = e.response.status_code if e.response else 0
                response_text = e.response.text[:200] if e.response else "No response"
                
                self.logger.error(f"HTTP {status} on attempt {attempt+1}/{self.MAX_RETRIES}")
                self.logger.debug(f"Response: {response_text}")
                
                if status == 400:
                    self.logger.error(f"Bad request for {clean_symbol} - check symbol exists")
                    break
                elif status == 422:
                    self.logger.error(f"Validation error for {clean_symbol} - symbol may not exist")
                    break
                elif status == 429:
                    # Rate limit - use exponential backoff
                    if attempt < self.MAX_RETRIES - 1:
                        delay = self._handle_rate_limit_error(cache_key, attempt)
                        time.sleep(delay)
                        continue
                    else:
                        self.logger.error(f"Max retries exceeded due to rate limiting")
                        break
                elif status >= 500:
                    # Server error - retry with backoff
                    if attempt < self.MAX_RETRIES - 1:
                        delay = 2 ** attempt
                        self.logger.warning(f"Server error, retrying in {delay}s")
                        time.sleep(delay)
                        continue
                    else:
                        break
                else:
                    # Other HTTP errors
                    if attempt < self.MAX_RETRIES - 1:
                        time.sleep(1)
                        continue
                    break

            except requests.exceptions.RequestException as e:
                self.logger.error(f"Request error on attempt {attempt+1}: {e}")
                if attempt < self.MAX_RETRIES - 1:
                    delay = 1 * (2 ** attempt)  # Exponential backoff
                    time.sleep(delay)
                    continue
                break

            except ValueError as e:
                self.logger.error(f"Value error: {e}")
                break
                
            except Exception as e:
                self.logger.error(f"Attempt {attempt+1} unexpected error: {e}")
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(1)
                    continue
                break

        # Return empty result on failure
        self.logger.warning(f"Failed to fetch candles for {clean_symbol} after {self.MAX_RETRIES} attempts")
        return {"result": {"list": []}}

    def _parse_hyperliquid_candles(self, raw_candles):
        """
        Parse Hyperliquid candle data into standard OHLCV format.
        
        Hyperliquid candles typically come as objects with keys like:
        {"T": timestamp, "o": open, "h": high, "l": low, "c": close, "v": volume}
        or as arrays [timestamp, open, high, low, close, volume]
        """
        candles = []
        
        if not raw_candles:
            return candles
            
        for candle in raw_candles:
            try:
                if isinstance(candle, dict):
                    # Object format: {"T": timestamp, "o": open, "h": high, "l": low, "c": close, "v": volume}
                    if "T" in candle or "t" in candle:  # timestamp key
                        timestamp = candle.get("T") or candle.get("t") or candle.get("time") or candle.get("timestamp")
                        open_price = candle.get("o") or candle.get("open")
                        high_price = candle.get("h") or candle.get("high")
                        low_price = candle.get("l") or candle.get("low")
                        close_price = candle.get("c") or candle.get("close")
                        volume = candle.get("v") or candle.get("volume") or 0
                        
                        # Convert to standard format: [timestamp, open, high, low, close, volume]
                        if all(x is not None for x in [timestamp, open_price, high_price, low_price, close_price]):
                            candles.append([
                                int(timestamp),
                                float(open_price),
                                float(high_price),
                                float(low_price),
                                float(close_price),
                                float(volume)
                            ])
                            
                elif isinstance(candle, (list, tuple)) and len(candle) >= 5:
                    # Array format: [timestamp, open, high, low, close, volume]
                    candles.append([
                        int(candle[0]),      # timestamp
                        float(candle[1]),    # open
                        float(candle[2]),    # high
                        float(candle[3]),    # low
                        float(candle[4]),    # close
                        float(candle[5] if len(candle) > 5 else 0)  # volume
                    ])
                    
            except (ValueError, TypeError, IndexError) as e:
                self.logger.warning(f"Failed to parse candle {candle}: {e}")
                continue
                
        # Sort candles by timestamp (oldest first)
        candles.sort(key=lambda x: x[0])
        return candles

    def get_ohlcv(self, symbol: str, timeframe: str = '1m', since: int = None, limit: int = 500) -> List[List]:
        """
        Get OHLCV data for a symbol.
        
        Returns:
            List of [timestamp, open, high, low, close, volume] arrays
        """
        try:
            # Get data from Hyperliquid
            result = self.get_kline_direct(symbol, timeframe, limit)
            bars = result.get("result", {}).get("list", [])
            
            if not bars:
                self.logger.warning(f"No candle data returned for {symbol} {timeframe}")
                return []
                
            # Data should already be in the correct format from _parse_hyperliquid_candles
            # Just validate and return
            validated_bars = []
            for bar in bars:
                if isinstance(bar, list) and len(bar) >= 6:
                    validated_bars.append(bar)
                else:
                    self.logger.warning(f"Invalid bar format: {bar}")
                    
            return validated_bars
            
        except Exception as e:
            self.logger.error(f"get_ohlcv error ({symbol}): {e}", exc_info=True)
            return []

    def get_kline(self, symbol: str, interval: str, limit: int = 100):
        """
        Compatibility wrapper for get_kline method.
        
        Args:
            symbol: Trading symbol like "BTCUSDT"
            interval: Time interval like "1m", "5m", "1h" 
            limit: Number of candles (ignored for Hyperliquid)
            
        Returns:
            List of OHLCV data in format: [[timestamp, open, high, low, close, volume], ...]
        """
        try:
            # Use the existing get_ohlcv method
            result = self.get_ohlcv(symbol, interval, limit=limit)
            return result
        except Exception as e:
            self.logger.error(f"get_kline error for {symbol} {interval}: {e}")
            return []
        
    def _make_request(self, method, endpoint, params=None, data=None, max_retries=5, urgent=False):
        """Make an HTTP request to the Hyperliquid API with rate limiting and retry logic.
        
        Args:
            urgent: If True, skip rate limiting for time-critical operations like exits.
        """
        # Skip rate limiting for urgent requests (exits, emergency orders)
        if not urgent:
            self._wait_for_rate_limit(endpoint)
        
        url = f"{self.base_url}{endpoint}"
        headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        }
        
        for attempt in range(max_retries):
            try:
                if method.upper() == 'GET':
                    response = requests.get(url, headers=headers, params=params, timeout=10)
                else:
                    response = requests.post(url, headers=headers, json=data, params=params, timeout=10)
                
                response.raise_for_status()
                return response.json()
                
            except requests.exceptions.HTTPError as e:
                if e.response:
                    if e.response.status_code == 429:  # Too Many Requests
                        wait_time = (2 ** attempt) * 2
                        self.logger.warning(f"Rate limited on {endpoint}, waiting {wait_time}s before retry {attempt+1}/{max_retries}")
                        time.sleep(wait_time)
                        continue
                        
                    # Log error without full response body
                    self.logger.error(f"HTTP {e.response.status_code} error for {url}")
                        
                    if attempt < max_retries - 1 and e.response.status_code in [500, 502, 503, 504]:
                        time.sleep(1 * (attempt + 1))  # Retry on server errors
                        continue
                    return None
                    
            except requests.exceptions.RequestException as e:
                self.logger.error(f"Request failed for {url} (attempt {attempt+1}/{max_retries}): {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(1 * (attempt + 1))
                    continue
                return None
        
        self.logger.error(f"All {max_retries} attempts failed for {url}")
        return None

    def get_tickers(self):
        """Fetches all tickers from Hyperliquid API."""
        try:
            endpoint = "/info"
            payload = {"type": "allMids"}
            response = self._make_request("POST", endpoint, data=payload)
            
            if not response:
                self.logger.warning("Empty response received from tickers endpoint")
                return {}

            tickers = {}
            for key, value in response.items():
                # Ignore metadata keys
                if key.startswith('@'):
                    continue
                # Map Hyperliquid symbol to your system's format if needed
                mapped_key = key + "USDT" if not key.endswith("USDT") else key
                try:
                    tickers[mapped_key] = float(value)
                except Exception:
                    continue

            if not tickers:
                self.logger.warning("No valid ticker data found in response")
                return {}

            return tickers

        except Exception as e:
            self.logger.error(f"Error fetching tickers: {str(e)}", exc_info=True)
            return {}

    def get_balance(self) -> Optional[Dict[str, Any]]:
        """Fetch total equity from Hyperliquid."""
        try:
            self._wait_for_rate_limit("balance")
            payload = {
                "type": "clearinghouseState",  # Changed to camelCase
                "user": self.config["walletAddress"]  # just the address, not a dict
            }
            resp = self.session.post(
                "https://api.hyperliquid.xyz/info",
                json=payload,
                timeout=10
            )
            resp.raise_for_status()
            data = resp.json()
            
            # Extract equity from the clearinghouse state response
            equity = 0.0
            if isinstance(data, dict):
                # Try marginSummary first (this is where your balance is)
                margin_summary = data.get("marginSummary", {})
                if margin_summary and "accountValue" in margin_summary:
                    try:
                        equity = float(margin_summary["accountValue"])
                        self.logger.info(f"Found balance in marginSummary.accountValue: {equity}")
                    except (ValueError, TypeError) as e:
                        self.logger.error(f"Error converting accountValue '{margin_summary['accountValue']}' to float: {e}")
                
                # Fallback to other fields if marginSummary fails
                if equity == 0.0:
                    # Try withdrawable field as backup
                    if "withdrawable" in data:
                        try:
                            equity = float(data["withdrawable"])
                            self.logger.info(f"Found balance in withdrawable: {equity}")
                        except (ValueError, TypeError) as e:
                            self.logger.error(f"Error converting withdrawable '{data['withdrawable']}' to float: {e}")
                    
                    # Try crossMarginSummary as another backup
                    if equity == 0.0:
                        cross_margin = data.get("crossMarginSummary", {})
                        if cross_margin and "accountValue" in cross_margin:
                            try:
                                equity = float(cross_margin["accountValue"])
                                self.logger.info(f"Found balance in crossMarginSummary.accountValue: {equity}")
                            except (ValueError, TypeError) as e:
                                self.logger.error(f"Error converting crossMarginSummary.accountValue to float: {e}")
            
            self.logger.info(f"Final extracted equity: {equity}")
            return {"equity": float(equity)}
        except Exception as e:
            self.logger.error(f"get_balance error: {e}")
            return None

    def get_positions(self) -> List[Dict[str, Any]]:
        """Fetch open positions for the wallet."""
        try:
            self._wait_for_rate_limit("positions")
            payload = {
                "type": "user",
                "user": {"user": self.config["walletAddress"]}
            }
            resp = self.session.post(
                "https://api.hyperliquid.xyz/info",
                json=payload,
                timeout=10
            )
            resp.raise_for_status()
            data = resp.json()
            positions = data.get("assetPositions", []) or data.get("positions", [])
            return [p for p in positions if float(p.get("positionSize", 0)) > 0]
        except Exception as e:
            self.logger.error(f"get_positions error: {e}")
            return []


    def get_order_book(self, symbol: str, limit: int = 20) -> Dict[str, Any]:
        """
        Get order book data from Hyperliquid.
        
        Args:
            symbol: e.g., "BTC-USDT" or "BTCUSDT" or "SOL/USDC:USDC"
            limit: Number of levels (ignored, Hyperliquid returns max 20)
            
        Returns:
            {"bids": [[price, size], ...], "asks": [[price, size], ...]}
        """
        # Enhanced symbol cleaning for complex formats
        clean_symbol = symbol.upper()
        
        # Handle complex formats like "SOL/USDC:USDC"
        if ':' in clean_symbol:
            clean_symbol = clean_symbol.split(':')[0]  # Remove everything after ':'
        if '/' in clean_symbol:
            clean_symbol = clean_symbol.split('/')[0]  # Take only the base asset
        
        # Remove common suffixes
        for suffix in ['-USDT', 'USDT', '-PERP', 'PERP', '-USD', 'USD', '-USDC', 'USDC']:
            clean_symbol = clean_symbol.replace(suffix, '')

        cache_key = f"orderbook_{clean_symbol}"

        payload = {
            "type": "l2Book",
            "coin": clean_symbol
        }

        try:
            self.logger.debug(f"Fetching order book for {clean_symbol} (original: {symbol})")

            self._wait_for_rate_limit(cache_key)

            resp = self.session.post(
                "https://api.hyperliquid.xyz/info",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=15
            )
            resp.raise_for_status()
            data = resp.json()

            # Check for None response
            if data is None:
                self.logger.warning(f"Received None response for order book {clean_symbol}")
                return {"bids": [], "asks": [], "symbol": symbol}

            self.logger.debug(f"Order book response type: {type(data)}")

            if isinstance(data, dict):
                # Handle error responses
                if "error" in data:
                    error_msg = data["error"].get("message", str(data["error"])) if isinstance(data["error"], dict) else str(data["error"])
                    self.logger.error(f"API error for {clean_symbol}: {error_msg}")
                    return {"bids": [], "asks": [], "symbol": symbol}

                # Handle the actual Hyperliquid format: {"levels": [bids_array, asks_array]}
                if "levels" in data and isinstance(data["levels"], list) and len(data["levels"]) == 2:
                    bids_data = data["levels"][0] if isinstance(data["levels"][0], list) else []
                    asks_data = data["levels"][1] if isinstance(data["levels"][1], list) else []
                    
                    formatted_bids = []
                    formatted_asks = []

                    # Process bids
                    for bid in bids_data:
                        try:
                            if isinstance(bid, dict) and "px" in bid and "sz" in bid:
                                price = float(bid["px"])
                                size = float(bid["sz"])
                                if price > 0 and size > 0:
                                    formatted_bids.append([price, size])
                            else:
                                self.logger.warning(f"Unexpected bid format: {bid}")
                        except (ValueError, TypeError) as e:
                            self.logger.warning(f"Error parsing bid {bid}: {e}")
                            continue

                    # Process asks
                    for ask in asks_data:
                        try:
                            if isinstance(ask, dict) and "px" in ask and "sz" in ask:
                                price = float(ask["px"])
                                size = float(ask["sz"])
                                if price > 0 and size > 0:
                                    formatted_asks.append([price, size])
                            else:
                                self.logger.warning(f"Unexpected ask format: {ask}")
                        except (ValueError, TypeError) as e:
                            self.logger.warning(f"Error parsing ask {ask}: {e}")
                            continue

                    self.logger.debug(f"Successfully parsed order book for {clean_symbol}: {len(formatted_bids)} bids, {len(formatted_asks)} asks")
                    
                    return {
                        "bids": formatted_bids,
                        "asks": formatted_asks,
                        "symbol": symbol
                    }
                else:
                    self.logger.warning(f"No 'levels' field or invalid format for {clean_symbol}: {data}")
                    return {"bids": [], "asks": [], "symbol": symbol}

            else:
                self.logger.error(f"Unexpected response format for order book {clean_symbol}: {type(data)} - {data}")
                return {"bids": [], "asks": [], "symbol": symbol}

        except requests.exceptions.HTTPError as e:
            if e.response and e.response.status_code == 429:
                self.logger.error(f"Rate limited on order book request for {symbol}")
            else:
                self.logger.error(f"HTTP error getting order book for {symbol}: {e}")
            return {"bids": [], "asks": [], "symbol": symbol}
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Request error getting order book for {symbol}: {e}")
            return {"bids": [], "asks": [], "symbol": symbol}
        except Exception as e:
            self.logger.error(f"Unexpected error getting order book for {symbol}: {e}")
            return {"bids": [], "asks": [], "symbol": symbol}


    def place_order(self, symbol: str, side: str, qty: float, order_type="market", price=None, leverage=None, **kwargs) -> Optional[Dict[str, Any]]:
        """Place a trade on Hyperliquid using official SDK structure."""
        try:
            resolved = self.resolve_symbol(symbol)
            if not resolved:
                self.logger.error(f"Unsupported symbol for order: {symbol}")
                return None
            if qty <= 0:
                self.logger.error(f"Invalid order qty: {qty}")
                return None
                
            # Extract coin name (BTC-USD -> BTC, BTCUSDT -> BTC)
            if '-USD' in resolved:
                coin = resolved.replace('-USD', '')
            elif 'USDT' in resolved:
                coin = resolved.replace('USDT', '')
            else:
                coin = resolved
                
            # CRITICAL: Get asset index from cached meta info
            asset_index = self.name_to_asset.get(coin)
            if asset_index is None:
                self.logger.error(f"Could not find asset index for {coin}")
                return None
                
            # Get asset-specific quantity precision from cached meta info
            sz_decimals = self.asset_to_sz_decimals.get(asset_index, 2)
            
            # Prepare order parameters
            is_buy = side.lower() in ['buy', 'long']
            reduce_only = kwargs.get("reduce_only", False)
            
            # Get current market price for market orders or price validation
            if order_type == "market" or price is None:
                current_price = self._get_current_market_price(resolved)
                if current_price is None:
                    self.logger.error(f"Could not get current price for {resolved}")
                    return None
                
                if order_type == "market":
                    # Use aggressive pricing for market orders (IOC)
                    if is_buy:
                        limit_px = current_price * 1.02  # 2% above market
                    else:
                        limit_px = current_price * 0.98  # 2% below market
                else:
                    limit_px = price if price is not None else current_price
            else:
                limit_px = price
                current_price = price
            
            # Ensure minimum order value of $10
            order_value = qty * current_price
            min_order_value = 10.0
            
            if order_value < min_order_value:
                min_qty = min_order_value / current_price
                self.logger.warning(f"Order value ${order_value:.2f} below $10 minimum. Adjusting qty from {qty} to {min_qty:.6f}")
                qty = min_qty
                order_value = qty * current_price
                self.logger.info(f"Adjusted order: {coin} {side} {qty:.6f} (value: ${order_value:.2f})")
            
            # Create order request using official SDK structure
            order_request = {
                "coin": coin,
                "is_buy": is_buy,
                "sz": qty,
                "limit_px": limit_px,
                "order_type": {"limit": {"tif": "Ioc" if order_type == "market" else "Gtc"}},
                "reduce_only": reduce_only,
            }
            
            self.logger.info(f"Order request: {order_request}")
            
            # Convert to order wire using official SDK method
            order_wire = self.order_request_to_order_wire(order_request, asset_index)
            self.logger.info(f"Order wire: {order_wire}")
            
            # Create order action using official SDK method
            order_action = self.order_wires_to_order_action([order_wire])
            self.logger.info(f"Order action: {order_action}")
            
            # Get timestamp
            timestamp = self.get_timestamp_ms()
            
            # Sign using official SDK method
            signature = self.sign_l1_action(
                self.wallet_account,
                order_action,
                None,  # vault_address (None for spot)
                timestamp,
                None,  # expires_after
                True   # is_mainnet
            )
            
            self.logger.info(f"Signature: {signature}")
            
            # Create final payload
            payload = {
                "action": order_action,
                "nonce": timestamp,
                "signature": signature,
                "vaultAddress": None,
                "expiresAfter": None,
            }
            
            self.logger.info(f"Final payload: {payload}")
            
            # Send request - use max_retries=1 to prevent duplicate orders on retry
            # and urgent=True to skip rate limiting for faster execution
            response = self._make_request("POST", "/exchange", data=payload, max_retries=1, urgent=reduce_only)
            
            if response and response.get("status") == "ok":
                self.logger.info(f"Order placed successfully: {response}")
                
                # Extract order ID from response
                order_id = ""
                if response and "response" in response and "data" in response["response"]:
                    data = response["response"]["data"]
                    if isinstance(data, dict) and "statuses" in data:
                        statuses = data["statuses"]
                        if statuses and len(statuses) > 0:
                            if "filled" in statuses[0]:
                                order_id = statuses[0]["filled"].get("oid", "")
                            elif "resting" in statuses[0]:
                                order_id = statuses[0]["resting"].get("oid", "")

                # Log trade
                self._log_trade(
                    symbol=resolved,
                    side=side,
                    qty=qty,
                    price=str(limit_px),
                    order_type=order_type,
                    order_id=str(order_id),
                    response=response,
                    metadata={
                        'leverage': leverage,
                        'reduce_only': reduce_only,
                        'asset_index': asset_index,
                        'sz_decimals': sz_decimals,
                        'current_market_price': current_price,
                        **kwargs.get('metadata', {})
                    }
                )
                return response
            else:
                self.logger.error(f"Order failed: {response}")
                self._log_trade(
                    symbol=resolved,
                    side=side,
                    qty=qty,
                    price=str(limit_px),
                    order_type=order_type,
                    order_id="",
                    response=response or {"status": "error", "error": "No response received"},
                    metadata={
                        'leverage': leverage,
                        'reduce_only': reduce_only,
                        'asset_index': asset_index,
                        'sz_decimals': sz_decimals,
                        'current_market_price': current_price,
                        **kwargs.get('metadata', {})
                    }
                )
                return None
                    
        except Exception as e:
            self.logger.error(f"place_order error ({symbol}): {e}")
            import traceback
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            
            self._log_trade(
                symbol=symbol,
                side=side,
                qty=qty,
                price=str(price) if price else "unknown",
                order_type=order_type,
                order_id="",
                response={"status": "exception", "error": str(e)},
                metadata={
                    'leverage': leverage,
                    'exception': str(e),
                    **kwargs.get('metadata', {})
                }
            )
            return None

    def get_meta_info(self):
        """Get asset metadata from Hyperliquid and cache it."""
        try:
            response = self._make_request("POST", "/info", data={"type": "meta"})
            if response and 'universe' in response:
                self.meta_info = response['universe']
                
                # Clear and rebuild asset mappings
                self.name_to_asset.clear()
                self.asset_to_sz_decimals.clear()
                self.asset_meta.clear()
                
                # Build asset mappings like official SDK
                for i, asset_info in enumerate(self.meta_info):
                    name = asset_info.get('name', '')
                    if name:
                        self.name_to_asset[name] = i
                        self.asset_to_sz_decimals[i] = asset_info.get('szDecimals', 2)
                        self.asset_meta[i] = asset_info
                
                self.logger.info(f"Loaded {len(self.meta_info)} assets with mappings")
                return self.meta_info
            else:
                self.logger.error("Failed to get meta info from Hyperliquid")
                return []
        except Exception as e:
            self.logger.error(f"Error getting meta info: {e}")
            return []

    def order_request_to_order_wire(self, order_request, asset):
        """Convert order request to wire format (exact SDK logic)."""
        sz_decimals = self.asset_to_sz_decimals.get(asset, 2)
        
        # Format size with proper decimals
        sz_str = f"{order_request['sz']:.{sz_decimals}f}".rstrip('0').rstrip('.')
        if not sz_str or sz_str == '.':
            sz_str = "0"
        
        order_wire = {
            "a": asset,  # asset index as integer
            "b": order_request["is_buy"],
            "p": self.float_to_wire(order_request["limit_px"], asset),
            "s": sz_str,
            "r": order_request["reduce_only"],
            "t": order_request["order_type"],
        }
        
        if "cloid" in order_request and order_request["cloid"] is not None:
            order_wire["c"] = order_request["cloid"]
        
        return order_wire

    def order_wires_to_order_action(self, order_wires, builder=None):
        """Convert order wires to action (exact SDK logic)."""
        action = {
            "type": "order",
            "orders": order_wires,
            "grouping": "na",
        }
        
        if builder is not None:
            action["builder"] = builder
        
        return action

    def sign_l1_action(self, wallet, action, active_pool, nonce, expires_after, is_mainnet):
        """Sign L1 action using official Hyperliquid SDK method."""
        try:
            from eth_account.messages import encode_typed_data
            import msgpack
            from eth_utils import keccak, to_hex
            
            # Hyperliquid's action_hash method
            data = msgpack.packb(action)
            data += nonce.to_bytes(8, "big")
            if active_pool is None:
                data += b"\x00"
            else:
                data += b"\x01"
                data += bytes.fromhex(active_pool[2:] if active_pool.startswith("0x") else active_pool)
            if expires_after is not None:
                data += b"\x00"
                data += expires_after.to_bytes(8, "big")
            
            action_hash = keccak(data)
            
            # Construct phantom agent
            phantom_agent = {
                "source": "a" if is_mainnet else "b",
                "connectionId": action_hash
            }
            
            # Create EIP-712 structured data
            structured_data = {
                "domain": {
                    "chainId": 1337,
                    "name": "Exchange",
                    "verifyingContract": "0x0000000000000000000000000000000000000000",
                    "version": "1",
                },
                "types": {
                    "Agent": [
                        {"name": "source", "type": "string"},
                        {"name": "connectionId", "type": "bytes32"},
                    ],
                    "EIP712Domain": [
                        {"name": "name", "type": "string"},
                        {"name": "version", "type": "string"},
                        {"name": "chainId", "type": "uint256"},
                        {"name": "verifyingContract", "type": "address"},
                    ],
                },
                "primaryType": "Agent",
                "message": phantom_agent,
            }
            
            # Sign using EIP-712
            encoded_data = encode_typed_data(full_message=structured_data)
            signed = wallet.sign_message(encoded_data)
            
            return {
                "r": to_hex(signed.r),
                "s": to_hex(signed.s),
                "v": signed.v
            }
            
        except Exception as e:
            self.logger.error(f"Error signing L1 action: {e}")
            return None

    def _log_trade(self, symbol: str, side: str, qty: float, price: str, order_type: str, order_id: str, response: dict, metadata: dict = None):
        """Log every Hyperliquid trade to trade_history_hyperliquid.json for persistent tracking."""
        try:
            import json
            import os
            from datetime import datetime
            
            # Create trade record
            trade_record = {
                "timestamp": datetime.now().isoformat(),
                "exchange": "hyperliquid",
                "symbol": symbol,
                "side": side.lower(),
                "quantity": float(qty),
                "price": price,
                "order_type": order_type,
                "order_id": order_id,
                "status": response.get("status", "unknown"),
                "response": response,
                "metadata": metadata or {}
            }
            
            # Add execution details if available
            if response and response.get("status") == "ok":
                trade_record["execution_status"] = "filled"
                # Extract actual fill price if available in response
                if "response" in response and "data" in response.get("response", {}):
                    data = response["response"]["data"]
                    if isinstance(data, dict) and "statuses" in data:
                        statuses = data["statuses"]
                        if statuses and len(statuses) > 0:
                            status = statuses[0]
                            if "filled" in status:
                                trade_record["filled_qty"] = status["filled"]["totalSz"]
                                trade_record["avg_fill_price"] = status["filled"]["avgPx"]
            else:
                trade_record["execution_status"] = "failed"
                trade_record["error"] = response.get("error", "Unknown error")
            
            # File path for trade history
            trade_file = os.path.join(os.path.dirname(__file__), "trade_history_hyperliquid.json")
            
            # Load existing trades or create new list
            trades = []
            if os.path.exists(trade_file):
                try:
                    with open(trade_file, 'r') as f:
                        trades = json.load(f)
                except (json.JSONDecodeError, FileNotFoundError):
                    trades = []
            
            # Add new trade
            trades.append(trade_record)
            
            # Keep only last 10,000 trades to prevent file from growing too large
            if len(trades) > 10000:
                trades = trades[-10000:]
            
            # Write back to file
            with open(trade_file, 'w') as f:
                json.dump(trades, f, indent=2, default=str)
            
            self.logger.info(f"Trade logged to {trade_file}: {symbol} {side} {qty} @ {price}")
            
        except Exception as e:
            self.logger.error(f"Failed to log trade to JSON: {e}")
            # Don't let logging errors break trading
            pass

    def _get_current_market_price(self, symbol: str) -> Optional[float]:
        """Get current market price for a symbol using order book data."""
        try:
            self.logger.debug(f"Getting current market price for {symbol}")
            
            # Use the existing get_order_book method with full symbol
            order_book = self.get_order_book(symbol)
            
            if not order_book or not order_book.get("bids") or not order_book.get("asks"):
                self.logger.warning(f"No order book data for {symbol}")
                return None
            
            bids = order_book["bids"]
            asks = order_book["asks"]
            
            if not bids or not asks:
                self.logger.warning(f"Empty bids or asks for {symbol}")
                return None
            
            # Get best bid and ask prices
            best_bid = float(bids[0][0])  # [price, size]
            best_ask = float(asks[0][0])  # [price, size]
            
            # Calculate mid price
            mid_price = (best_bid + best_ask) / 2
            
            self.logger.debug(f"Market price for {symbol}: bid={best_bid}, ask={best_ask}, mid={mid_price}")
            return mid_price
            
        except Exception as e:
            self.logger.error(f"Error getting current market price for {symbol}: {e}")
            # Fallback to ticker data if order book fails
            try:
                tickers = self.get_tickers()
                # Try the symbol as-is first, then try converting format
                ticker_key = symbol
                if ticker_key not in tickers:
                    # Convert BTC-USD to BTCUSDT format for ticker lookup
                    if '-USD' in symbol:
                        ticker_key = symbol.replace('-USD', 'USDT')
                    elif 'USDT' not in symbol:
                        ticker_key = f"{symbol}USDT"
                
                if ticker_key in tickers:
                    price = float(tickers[ticker_key])
                    self.logger.info(f"Using ticker fallback price for {symbol} (key: {ticker_key}): {price}")
                    return price
                else:
                    self.logger.warning(f"No ticker data found for {symbol} or {ticker_key}")
            except Exception as fallback_e:
                self.logger.error(f"Ticker fallback also failed for {symbol}: {fallback_e}")
            
            return None

    def _sign_request(self, payload):
        """Sign a request payload using the new official SDK method."""
        try:
            # Get the action from payload
            action = payload.get('action')
            if not action:
                self.logger.error("No action found in payload")
                return ""
            
            # Get timestamp
            nonce = payload.get('nonce', self.get_timestamp_ms())
            
            # Use the new sign_l1_action method
            signature = self.sign_l1_action(
                self.wallet_account,  # API agent wallet
                action,
                None,  # vault_address
                nonce,
                None,  # expires_after
                True   # is_mainnet
            )
            
            return signature
            
        except Exception as e:
            self.logger.error(f"Error signing request: {e}")
            import traceback
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            return ""

    def get_timestamp_ms(self):
        """Get current timestamp in milliseconds."""
        import time
        return int(time.time() * 1000)

    def float_to_wire(self, x, asset_index=None):
        """Convert float to string with proper precision (official SDK method)."""
        if x == 0:
            return "0"
        
        # Official SDK logic: round to 5 significant figures
        # Then adjust decimals based on asset type
        formatted = float(f"{x:.5g}")
        
        if asset_index is not None:
            # spot assets start at 10000
            is_spot = asset_index >= 10_000
            # 6 decimals for perps, 8 decimals for spot
            max_decimals = 8 if is_spot else 6
            sz_decimals = self.asset_to_sz_decimals.get(asset_index, 0)
            precision = max_decimals - sz_decimals
            formatted = round(formatted, max(0, precision))
        
        # Convert to string and remove trailing zeros
        result = f"{formatted:.10f}".rstrip('0').rstrip('.')
        return result if result else "0"


    def close_position(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Close an existing position."""
        try:
            resolved = self.resolve_symbol(symbol)
            if not resolved:
                return None
            pos = self.client.fetch_positions([resolved])[0]
            amt = pos.get("contracts", 0)
            if not amt:
                self.logger.info(f"No open position for {resolved}")
                return None
            side = "sell" if pos.get("side") == "long" else "buy"
            price = float(self.client.fetch_ticker(resolved).get('last', 0))
            return self.place_order(resolved, side, amt, "market", price, params={"reduce_only": True})
        except Exception as e:
            self.logger.error(f"close_position error ({symbol}): {e}")
            return None

    def set_leverage(self, symbol: str, leverage: int) -> bool:
        """Set leverage level for a given symbol, respecting symbol-specific limits."""
        try:
            resolved = self.resolve_symbol(symbol)
            if not resolved:
                self.logger.error(f"Could not resolve symbol: {symbol}")
                return False

            # Define symbol-specific max leverage
            symbol_max_leverage = {
                'BTCUSDT': 40,
                'ETHUSDT': 25,
                'SOLUSDT': 20,
                'BNBUSDT': 10,
                'XRPUSDT': 10,
                'SUIUSDT': 10
            }.get(symbol, 10)  # Default to 10x

            # Validate leverage range
            if not (1 <= leverage <= symbol_max_leverage):
                self.logger.error(
                    f"Leverage {leverage} invalid for {symbol} — must be between 1 and {symbol_max_leverage}x"
                )
                return False

            # Get asset index from symbol
            asset_index = self._get_asset_index(resolved)
            if asset_index is None:
                self.logger.error(f"Could not find asset index for {resolved}")
                return False

            # Extract coin name for logging
            coin = resolved.split('-')[0] if '-' in resolved else resolved.replace('USDT', '').replace('USD', '')

            self.logger.info(f"Setting leverage to {leverage}x for {coin} (asset {asset_index})")

            # Construct leverage update payload
            action = {
                "type": "updateLeverage",
                "asset": asset_index,
                "isCross": True,
                "leverage": leverage
            }

            payload = {
                "action": action,
                "nonce": int(time.time() * 1000)
            }

            signature = self._sign_request(payload)
            if not signature:
                self.logger.error("Failed to sign leverage request")
                return False

            payload["signature"] = signature

            self.logger.debug(f"Leverage payload: {json.dumps(payload, indent=2)}")

            response = self._make_request("POST", "/exchange", data=payload)

            if response and response.get("status") == "ok":
                self.logger.info(f"Successfully set leverage to {leverage}x for {coin}")
                return True
            else:
                self.logger.error(f"Failed to set leverage for {coin}: {response}")
                return False

        except Exception as e:
            self.logger.error(f"set_leverage error ({symbol}): {e}")
            import traceback
            self.logger.debug(f"Full traceback: {traceback.format_exc()}")
            return False


    def _get_asset_index(self, symbol: str) -> Optional[int]:
        """Get the asset index for a symbol from the meta data.
        
        Uses cached name_to_asset mapping first to avoid redundant API calls.
        Only falls back to fresh API call if cache miss.
        """
        try:
            # Extract coin name from symbol
            coin = symbol.upper().replace('-USD', '').replace('USDT', '').replace('-PERP', '').strip()
            
            # Try cache first (fast path - no API call)
            if coin in self.name_to_asset:
                cached_index = self.name_to_asset[coin]
                self.logger.debug(f"Asset index for {coin} found in cache: {cached_index}")
                return cached_index
            
            # Also try original symbol in cache
            if symbol in self.name_to_asset:
                cached_index = self.name_to_asset[symbol]
                self.logger.debug(f"Asset index for {symbol} found in cache: {cached_index}")
                return cached_index
            
            # Cache miss - refresh meta and try again (slow path)
            self.logger.info(f"Asset index cache miss for {coin}, refreshing meta...")
            self.get_meta_info()
            
            # Try cache again after refresh
            if coin in self.name_to_asset:
                return self.name_to_asset[coin]
            if symbol in self.name_to_asset:
                return self.name_to_asset[symbol]
            
            self.logger.warning(f"Asset index not found for symbol: {symbol} (coin: {coin})")
            return None
            
        except Exception as e:
            self.logger.error(f"Error getting asset index for {symbol}: {e}")
            return None

class BrokerManager:
    """
    Manages broker clients for multiple exchanges and environments.
    Enhanced with robust error handling and fallback mechanisms.
    """
    def __init__(self, config):
        import logging
        import traceback

        self.logger = logging.getLogger("BrokerManager")
        self.broker = "bybit"
        self.environment = "demo"  # default to demo trading
        self.broker_client = None

        # Validate config keys
        required_keys = [
            "BYBIT_TESTNET_KEY", "BYBIT_TESTNET_SECRET",
            "BYBIT_MAINNET_KEY", "BYBIT_MAINNET_SECRET",
            "BYBIT_DEMO_KEY",    "BYBIT_DEMO_SECRET"
        ]
        for k in required_keys:
            if k not in config:
                self.logger.error(f"Missing required config key: {k}")
                raise KeyError(f"Missing required config key: {k}")

        # Log masked API keys for debugging
        for key_name in ["BYBIT_TESTNET_KEY", "BYBIT_MAINNET_KEY", "BYBIT_DEMO_KEY"]:
            api_key = config.get(key_name, "")
            if api_key and len(api_key) > 8:
                masked_key = api_key[:4] + '****' + api_key[-4:]
                self.logger.info(f"{key_name}: {masked_key}")

        # Initialize clients with robust error handling
        self.clients = {}
        
        # Initialize testnet client
        try:
            self.logger.info("Initializing Bybit testnet client...")
            self.clients["bybit_testnet"] = BybitClient(
                config["BYBIT_TESTNET_KEY"], config["BYBIT_TESTNET_SECRET"], testnet=True
            )
            self.logger.info("[SUCCESS] Bybit testnet client initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize Bybit testnet client: {str(e)}")
            self.logger.debug(f"Traceback: {traceback.format_exc()}")
            # Will create a mock client later if needed
        
        # Initialize mainnet client
        try:
            self.logger.info("Initializing Bybit mainnet client...")
            self.clients["bybit_mainnet"] = BybitClient(
                config["BYBIT_MAINNET_KEY"], config["BYBIT_MAINNET_SECRET"], testnet=False
            )
            self.logger.info("[SUCCESS] Bybit mainnet client initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize Bybit mainnet client: {str(e)}")
            self.logger.debug(f"Traceback: {traceback.format_exc()}")
            # Will create a mock client later if needed
        
        # Initialize demo client
        try:
            self.logger.info("Initializing Bybit demo client...")
            self.clients["bybit_demo"] = BybitClient(
                config["BYBIT_DEMO_KEY"], config["BYBIT_DEMO_SECRET"], testnet=False, is_demo=True
            )
            self.logger.info("[SUCCESS] Bybit demo client initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize Bybit demo client: {str(e)}")
            self.logger.error("This is likely due to API key validation issues with Bybit")
            self.logger.debug(f"Traceback: {traceback.format_exc()}")
            
            # Try alternative initialization for demo client
            try:
                self.logger.info("Trying alternative initialization for demo client...")
                from pybit.unified_trading import HTTP
                
                # Try with explicit domain parameter and demo=True
                session = HTTP(
                    testnet=False,
                    api_key=config["BYBIT_DEMO_KEY"],
                    api_secret=config["BYBIT_DEMO_SECRET"],
                    domain="api.bybit.com",  # Explicitly set domain
                    demo=True  # Add demo parameter for demo trading
                )
                
                # Create a client wrapper
                demo_client = type('BybitClient', (), {})()
                demo_client.session = session
                demo_client.testnet = False
                demo_client.is_testnet = False
                demo_client.is_demo = True  # Add is_demo flag
                demo_client.allow_trading = True
                demo_client.logger = logging.getLogger("BybitDemoClient")
                
                # Add minimal required methods
                demo_client.verify_environment = lambda: True
                demo_client.get_wallet_balance = session.get_wallet_balance
                
                self.clients["bybit_demo"] = demo_client
                self.logger.info("[SUCCESS] Alternative demo client initialization successful")
            except Exception as e2:
                self.logger.error(f"Failed to initialize alternative demo client: {str(e2)}")
                self.logger.error("Will use mock client as fallback when requested")

    def get_client(self, broker=None, environment=None):
        """
        Get the appropriate broker client with robust error handling

        Args:
            broker: Optional broker name to override self.broker
            environment: Optional environment to override self.environment

        Returns:
            object: Broker client or None if error
        """
        try:
            # Use provided values or instance defaults
            broker = broker or getattr(self, 'broker', 'bybit')
            environment = environment or getattr(self, 'environment', 'demo')

            # Support "demo" environment for paper trading
            if environment == "demo":
                client_key = f"{broker}_demo"
            elif environment == "mainnet":
                client_key = f"{broker}_mainnet"
            else:
                client_key = f"{broker}_testnet"

            # Check if client exists in our clients dictionary
            if client_key in self.clients:
                client = self.clients[client_key]
                self.logger.info(f"Using existing client for {client_key}")
                return client

            # If we get here, we need to create a new client
            self.logger.info(f"No existing client for {client_key}, creating one...")

            from pybit.unified_trading import HTTP
            import os
            import time

            if environment == "demo":
                api_key = os.environ.get("BYBIT_DEMO_KEY", "")
                api_secret = os.environ.get("BYBIT_DEMO_SECRET", "")
                testnet = False
                endpoint = "https://api.bybit.com"
                env_name = "demo"
            elif environment == "mainnet":
                api_key = os.environ.get("BYBIT_MAINNET_KEY", "")
                api_secret = os.environ.get("BYBIT_MAINNET_SECRET", "")
                testnet = False
                endpoint = "https://api.bybit.com"
                env_name = "mainnet"
            else:  # testnet
                api_key = os.environ.get("BYBIT_TESTNET_KEY", "")
                api_secret = os.environ.get("BYBIT_TESTNET_SECRET", "")
                testnet = True
                endpoint = "https://api-testnet.bybit.com"
                env_name = "testnet"

            # Log masked API key
            if api_key and len(api_key) > 8:
                masked_key = api_key[:4] + '****' + api_key[-4:]
                self.logger.info(f"Using API key for {env_name}: {masked_key}")

            # Try multiple initialization approaches with retry logic
            max_retries = 3
            for retry in range(max_retries):
                try:
                    self.logger.info(f"Attempt {retry+1}/{max_retries} to initialize {env_name} client")

                    # Try standard initialization first
                    client = HTTP(
                        api_key=api_key,
                        api_secret=api_secret,
                        endpoint=endpoint
                    )

                    # Test the connection
                    self.logger.info("Testing API connection...")
                    server_time = client.get_server_time()
                    self.logger.info(f"Connection successful. Server time: {server_time.get('time', 'unknown')}")

                    # Set additional attributes
                    client.is_testnet = testnet
                    client.allow_trading = not testnet  # Only allow trading if NOT testnet

                    # Store the client
                    self.broker_client = client
                    self.clients[client_key] = client
                    self.logger.info(f"[SUCCESS] Created {environment} client: is_testnet={testnet}, allow_trading={client.allow_trading}")
                    return client

                except Exception as e:
                    if retry < max_retries - 1:
                        self.logger.warning(f"Attempt {retry+1} failed: {str(e)}. Retrying in {(retry+1)*2} seconds...")
                        time.sleep((retry+1) * 2)  # Exponential backoff
                    else:
                        self.logger.error(f"All {max_retries} attempts failed: {str(e)}")
                        break

            # If we get here, all attempts failed - create a mock client
            self.logger.warning(f"Creating mock client for {environment} as fallback")

            class MockSession:
                def place_order(self, **kwargs):
                    import time
                    return {"retCode": 0, "result": {"orderId": f"mock-order-{int(time.time())}"}}
                def get_server_time(self):
                    import time
                    return {"time": int(time.time() * 1000)}
                def get_tickers(self, **kwargs):
                    return {"retCode": 0, "result": {"list": [{"symbol": kwargs.get("symbol", "BTCUSDT"), "lastPrice": "50000", "bid1Price": "49950", "ask1Price": "50050"}]}}
                def get_positions(self, **kwargs):
                    return {"retCode": 0, "result": {"list": []}}
                def get_wallet_balance(self, **kwargs):
                    return {"retCode": 0, "result": {"list": [{"coin": "USDT", "equity": "10000", "walletBalance": "10000", "availableToWithdraw": "10000"}]}}
                def get_open_orders(self, **kwargs):
                    return {"retCode": 0, "result": {"list": []}}
                def get_kline(self, **kwargs):
                    import time, random
                    now = int(time.time() * 1000)
                    interval = kwargs.get("interval", "1")
                    limit = int(kwargs.get("limit", 100))
                    interval_ms = 60 * 1000
                    if interval == "5": interval_ms = 5 * 60 * 1000
                    elif interval == "15": interval_ms = 15 * 60 * 1000
                    elif interval == "30": interval_ms = 30 * 60 * 1000
                    elif interval == "60": interval_ms = 60 * 60 * 1000
                    elif interval == "240": interval_ms = 4 * 60 * 60 * 1000
                    elif interval == "D": interval_ms = 24 * 60 * 60 * 1000
                    data = []
                    base_price = 50000
                    for i in range(limit):
                        timestamp = now - (limit - i) * interval_ms
                        price = base_price + random.uniform(-500, 500)
                        high = price + random.uniform(50, 200)
                        low = price - random.uniform(50, 200)
                        open_price = price - random.uniform(-100, 100)
                        volume = random.uniform(1, 10)
                        turnover = volume * price
                        data.append([
                            str(timestamp),
                            str(open_price),
                            str(high),
                            str(low),
                            str(price),
                            str(volume),
                            str(turnover)
                        ])
                    return {"retCode": 0, "result": {"list": data}}
                def get_orderbook(self, **kwargs):
                    import random
                    symbol = kwargs.get("symbol", "BTCUSDT")
                    limit = int(kwargs.get("limit", 25))
                    base_price = 50000
                    bids = []
                    asks = []
                    for i in range(limit):
                        price = base_price - (i + 1) * 10 - random.uniform(0, 5)
                        size = random.uniform(0.1, 2.0)
                        bids.append([str(price), str(size)])
                    for i in range(limit):
                        price = base_price + (i + 1) * 10 + random.uniform(0, 5)
                        size = random.uniform(0.1, 2.0)
                        asks.append([str(price), str(size)])
                    return {"retCode": 0, "result": {"b": bids, "a": asks}}

            class MockBybitClient:
                def __init__(self, environment):
                    import logging
                    self.logger = logging.getLogger(f"MockBybitClient_{environment}")
                    self.is_testnet = (environment == "testnet")
                    self.allow_trading = (environment != "testnet")
                    self.environment = environment
                    self.session = MockSession()  # <-- No recursion!
                    self.logger.warning(f"⚠️ MOCK CLIENT ACTIVE for {environment} - Using simulated data")
                def verify_environment(self):
                    self.logger.info(f"MOCK: Verified environment: {self.environment}")
                    return not self.is_testnet

            # Create and store mock client
            mock_client = MockBybitClient(environment)
            self.clients[client_key] = mock_client
            self.broker_client = mock_client
            self.logger.warning(f"⚠️ Using mock client for {environment} - Real API connection failed")
            return mock_client

        except Exception as e:
            self.logger.error(f"Exception in get_client: {str(e)}")
            return None

class TickDataCollector:
    def __init__(self):
        self.tick_data = {}
        
        # Add these two lines for memory management
        self.MAX_COLLECTION_SIZE = 1000  # Maximum number of ticks to store per symbol
        self.last_cleanup_time = time.time()  # Track last cleanup time
        self.CLEANUP_INTERVAL = 300  # Clean up every 30 minutes
        
        # Rest of your existing initialization code
        self.last_save_time = None
        self.timeframe_windows = {
            '1m': 60,
            '5m': 300,
            '15m': 900,
            '1h': 3600,
            '4h': 14400,
            'D1': 86400
        }
        
        # Initialize ML components
        self.ml_training_data = []
        self.MIN_TRAINING_SAMPLES = 1000
        self.discrepancy_model = LinearRegression()
        
        # Initialize logging
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.DEBUG)
        handler = logging.FileHandler('tick_data_collector.log')
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        
        # Create necessary directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('discrepancy_data', exist_ok=True)
        os.makedirs('historical_data', exist_ok=True)
        os.makedirs('historical_data/klines', exist_ok=True)
        os.makedirs('historical_data/ticks', exist_ok=True)
        
        # Load existing model if available
        try:
            model_dir = r"C:\Users\spanp\OneDrive\Documents\GitHub\Another  Test\Main folder\ml_models"
            model_path = os.path.join(model_dir, 'discrepancy_model.pkl')
            self.discrepancy_model = joblib.load(model_path)
            self.logger.info("Loaded existing discrepancy model")
        except Exception:
            self.logger.info("No existing model found, starting fresh")
        
        # Initialize cache for kline data
        self.kline_cache = {}
        self.last_request_time = {}
        
        # Initialize rate limiting parameters
        self.REQUEST_INTERVAL = 1.0  # Minimum seconds between requests
        self.MAX_CANDLES_PER_REQUEST = 100  # Maximum candles to fetch at once
        
        # Enhanced rate limiting and backoff parameters
        self.BACKOFF_FACTOR = 2.0  # Exponential backoff factor
        self.MAX_RETRY_DELAY = 60.0  # Maximum delay between retries in seconds
        self.MAX_RETRIES = 5  # Maximum number of retries for API requests
        self.retry_counts = {}  # Track retry counts per request
        self.last_error_time = {}  # Track last error time for exponential backoff
        
        # Initialize data storage
        self.historical_klines = {}
        self.historical_ticks = {}
        self.data_stats = {}
        
        # Initialize database connection
        self._init_database()
        
        # Initialize data pipeline lock
        self.data_lock = threading.Lock()

    def _init_database(self):
        """Initialize SQLite database for historical data storage"""
        try:
            import sqlite3
            self.db_path = 'historical_data/market_data.db'
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self.cursor = self.conn.cursor()
            
            # Create tables if they don't exist
            self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS klines (
                symbol TEXT,
                timeframe TEXT,
                timestamp INTEGER,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                PRIMARY KEY (symbol, timeframe, timestamp)
            )
            ''')
            
            self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS ticks (
                symbol TEXT,
                timestamp INTEGER,
                price REAL,
                volume REAL,
                side TEXT,
                PRIMARY KEY (symbol, timestamp)
            )
            ''')
            
            self.cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_klines_symbol_time ON klines (symbol, timeframe, timestamp)
            ''')
            
            self.cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_ticks_symbol_time ON ticks (symbol, timestamp)
            ''')
            
            self.conn.commit()
            self.logger.info("Database initialized successfully")
        except Exception as e:
            self.logger.error(f"Database initialization error: {str(e)}")
            # Continue without database if it fails
            self.conn = None
            self.cursor = None

    def initialize(self, broker_client, environment):
        """Initialize the collector with broker client and environment"""
        self.broker_client = broker_client
        self.environment = environment

        # DO NOT try to alias `.session`
        self.logger.info(f"Initialized TickDataCollector for {environment} environment")


    def collect_tick(self, symbol, tick):
        """
        Collect and store a single tick
        
        Args:
            symbol: Trading symbol
            tick: Tick data dictionary with timestamp, price, volume, side
        """
        # Validate tick data
        if not all(k in tick for k in ['timestamp', 'price', 'volume', 'side']):
            self.logger.warning(f"Invalid tick data for {symbol}: {tick}")
            return
            
        # Check if cleanup is needed
        current_time = time.time()
        if current_time - self.last_cleanup_time > self.CLEANUP_INTERVAL:
            self._cleanup_old_data()
            self.last_cleanup_time = current_time
            
        # Initialize symbol data if needed
        if symbol not in self.tick_data:
            self.tick_data[symbol] = []
            
        # Add tick to memory
        self.tick_data[symbol].append({
            'timestamp': tick['timestamp'],
            'price': tick['price'],
            'volume': tick['volume'],
            'side': tick['side']
        })
        
        # Enforce collection size limit using MAX_COLLECTION_SIZE
        if len(self.tick_data[symbol]) > self.MAX_COLLECTION_SIZE:
            self.tick_data[symbol] = self.tick_data[symbol][-self.MAX_COLLECTION_SIZE:]
        
        # Update timeframe windows
        self._update_timeframe_windows(symbol, tick)
        
        # Store tick in database
        self._store_tick_in_db(symbol, tick)

    def _cleanup_old_data(self):
        """Clean up old data and free memory"""
        try:
            # Clean up tick data
            for symbol in self.tick_data:
                if len(self.tick_data[symbol]) > self.MAX_COLLECTION_SIZE:
                    self.tick_data[symbol] = self.tick_data[symbol][-self.MAX_COLLECTION_SIZE:]
                    
            # Force garbage collection
            gc.collect()
            
        except Exception as e:
            self.logger.error(f"Error in data cleanup: {str(e)}")

    def _store_tick_in_db(self, symbol, tick):
        """Store tick data in database"""
        if not self.conn:
            return
            
        try:
            with self.data_lock:
                self.cursor.execute(
                    '''
                    INSERT OR REPLACE INTO ticks 
                    (symbol, timestamp, price, volume, side)
                    VALUES (?, ?, ?, ?, ?)
                    ''',
                    (
                        symbol,
                        int(tick['timestamp']),
                        float(tick['price']),
                        float(tick['volume']),
                        str(tick['side'])
                    )
                )
                self.conn.commit()
                
                # Update stats
                if symbol not in self.data_stats:
                    self.data_stats[symbol] = {'ticks': 0}
                if 'ticks' not in self.data_stats[symbol]:
                    self.data_stats[symbol]['ticks'] = 0
                    
                self.data_stats[symbol]['ticks'] += 1
        except Exception as e:
            self.logger.error(f"Error storing tick in database: {str(e)}")

    def get_ohlcv(self, symbol, timeframe):
        """
        Get OHLCV data for a symbol and timeframe
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe string (e.g., '1m', '5m', etc.)
            
        Returns:
            List of OHLCV dictionaries or empty list on error
        """
        try:
            # Check if we have cached data
            cache_key = f"{symbol}_{timeframe}"
            current_time = int(time.time())
            
            if cache_key in self.kline_cache:
                cached_data = self.kline_cache[cache_key]
                if current_time - cached_data['timestamp'] < 60:  # Cache for 1 minute
                    return cached_data['data']
            
            # First try to get data from timeframe windows
            window_data = self._get_ohlcv_from_windows(symbol, timeframe)
            if window_data:
                # Update cache
                self.kline_cache[cache_key] = {
                    'data': window_data,
                    'timestamp': current_time
                }
                return window_data
                
            # If not available in windows, try database
            db_data = self._get_ohlcv_from_db(symbol, timeframe)
            if db_data:
                # Update cache
                self.kline_cache[cache_key] = {
                    'data': db_data,
                    'timestamp': current_time
                }
                return db_data
                
            # If still not available, fall back to API
            api_data = self._get_ohlcv_from_api(symbol, timeframe)
            if api_data:
                # Update cache
                self.kline_cache[cache_key] = {
                    'data': api_data,
                    'timestamp': current_time
                }
                return api_data
                
            # No data available
            return []
        except Exception as e:
            self.logger.error(f"Error getting OHLCV for {symbol} {timeframe}: {str(e)}")
            return []

    def _get_ohlcv_from_windows(self, symbol, timeframe):
        """Get OHLCV data from timeframe windows"""
        try:
            # Check if we have data for this symbol and timeframe
            if symbol not in self.timeframe_windows:
                return []
                
            if timeframe not in self.timeframe_windows[symbol]:
                return []
                
            window = self.timeframe_windows[symbol][timeframe]
            
            if not window.get('ticks', []):
                return []
                
            prices = [t['price'] for t in window['ticks']]
            volumes = [t['volume'] for t in window['ticks']]
            
            ohlcv = [{
                'timestamp': window['start_time'],
                'open': prices[0],
                'high': max(prices),
                'low': min(prices),
                'close': prices[-1],
                'volume': sum(volumes)
            }]
            
            return ohlcv
        except Exception as e:
            self.logger.error(f"Error getting OHLCV from windows: {str(e)}")
            return []

    def _get_ohlcv_from_db(self, symbol, timeframe, limit=1):
        """Get OHLCV data from database"""
        if not self.conn:
            return []
            
        try:
            with self.data_lock:
                self.cursor.execute(
                    '''
                    SELECT timestamp, open, high, low, close, volume
                    FROM klines
                    WHERE symbol = ? AND timeframe = ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                    ''',
                    (symbol, timeframe, limit)
                )
                rows = self.cursor.fetchall()
                
                if not rows:
                    return []
                    
                # Convert to list of dictionaries
                result = []
                for row in rows:
                    result.append({
                        'timestamp': row[0],
                        'open': row[1],
                        'high': row[2],
                        'low': row[3],
                        'close': row[4],
                        'volume': row[5]
                    })
                    
                return result
        except Exception as e:
            self.logger.error(f"Error getting OHLCV from database: {str(e)}")
            return []

    def _get_ohlcv_from_api(self, symbol, timeframe, limit=1):
        """Get OHLCV data from API with improved rate limiting and error handling"""
        try:
            # Convert timeframe to API format if needed
            api_timeframe = self._convert_timeframe(timeframe)
            
            # Create request key for tracking
            request_key = f"{symbol}_{timeframe}"
            
            # Check if we're in a backoff period for this request
            current_time = time.time()
            if request_key in self.last_error_time:
                last_error = self.last_error_time[request_key]
                retry_count = self.retry_counts.get(request_key, 0)
                
                # Calculate backoff time based on retry count (exponential)
                backoff_time = min(
                    self.REQUEST_INTERVAL * (self.BACKOFF_FACTOR ** retry_count),
                    self.MAX_RETRY_DELAY
                )
                
                time_since_error = current_time - last_error
                if time_since_error < backoff_time:
                    wait_time = backoff_time - time_since_error
                    self.logger.info(f"Backing off {symbol} {timeframe} for {wait_time:.2f}s (retry {retry_count})")
                    time.sleep(wait_time)
            
            # Get current time
            end_time = int(current_time * 1000)
            
            # Check if we have existing data to determine start time
            existing_data = self._get_ohlcv_from_db(symbol, timeframe, limit=1)
            if existing_data:
                # Only request data since our last record
                start_time = existing_data[0]['timestamp'] + 1
                self.logger.debug(f"Requesting incremental data for {symbol} {timeframe} since {start_time}")
            else:
                # No existing data, request a limited window
                start_time = end_time - (limit * self._get_interval_in_ms(timeframe))
                self.logger.debug(f"No existing data for {symbol} {timeframe}, requesting initial data")
            
            # Make API request with specific time range
            resp = hyperliquid_client.get_ohlcv(
                category="linear",
                symbol=symbol,
                interval=str(api_timeframe),
                startTime=start_time,
                endTime=end_time,
                limit=min(limit, self.MAX_CANDLES_PER_REQUEST)  # Enforce maximum candles per request
            )
            
            # Process response
            if isinstance(resp, dict) and "result" in resp and "list" in resp["result"]:
                # Reset retry count on success
                self.retry_counts[request_key] = 0
                
                klines = resp["result"]["list"]
                
                # Convert to standard format
                result = []
                for kline in klines:
                    # Bybit format: [timestamp, open, high, low, close, volume, ...]
                    result.append({
                        'timestamp': int(kline[0]),
                        'open': float(kline[1]),
                        'high': float(kline[2]),
                        'low': float(kline[3]),
                        'close': float(kline[4]),
                        'volume': float(kline[5])
                    })
                
                # Store in database
                self._store_klines_in_db(symbol, timeframe, result)
                
                return result
            else:
                # Check for rate limit or error messages
                if isinstance(resp, dict) and "ret_msg" in resp:
                    error_msg = resp.get("ret_msg", "")
                    if "too many visits" in error_msg.lower() or "rate limit" in error_msg.lower():
                        # Handle rate limiting specifically
                        self._handle_rate_limit_error(request_key)
                        self.logger.warning(f"Rate limit hit for {symbol} {timeframe}: {error_msg}")
                    else:
                        # Other API error
                        self._handle_api_error(request_key)
                        self.logger.warning(f"API error for {symbol} {timeframe}: {error_msg}")
                else:
                    self.logger.warning(f"Unexpected API response format: {resp}")
                
                return []
        except Exception as e:
            self._handle_api_error(request_key)
            self.logger.error(f"Error getting OHLCV from API: {str(e)}")
            return []

    def _handle_rate_limit_error(self, request_key):
        """Handle rate limit errors with exponential backoff"""
        current_time = time.time()
        self.last_error_time[request_key] = current_time
        
        # Increment retry count
        if request_key not in self.retry_counts:
            self.retry_counts[request_key] = 1
        else:
            self.retry_counts[request_key] += 1
        
        # Cap retry count
        if self.retry_counts[request_key] > self.MAX_RETRIES:
            self.retry_counts[request_key] = self.MAX_RETRIES

    def _handle_api_error(self, request_key):
        """Handle general API errors"""
        current_time = time.time()
        self.last_error_time[request_key] = current_time
        
        # Use a smaller backoff for general errors
        if request_key not in self.retry_counts:
            self.retry_counts[request_key] = 1
        else:
            self.retry_counts[request_key] = min(self.retry_counts[request_key] + 1, self.MAX_RETRIES)

    def _store_klines_in_db(self, symbol, timeframe, klines):
        """Store kline data in database"""
        if not self.conn or not klines:
            return
            
        try:
            with self.data_lock:
                # Prepare data for insertion
                records = []
                for kline in klines:
                    record = (
                        symbol,
                        timeframe,
                        int(kline['timestamp']),
                        float(kline['open']),
                        float(kline['high']),
                        float(kline['low']),
                        float(kline['close']),
                        float(kline['volume'])
                    )
                    records.append(record)
                
                # Batch insert
                self.cursor.executemany(
                    '''
                    INSERT OR REPLACE INTO klines 
                    (symbol, timeframe, timestamp, open, high, low, close, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ''',
                    records
                )
                self.conn.commit()
                
                # Update stats
                if symbol not in self.data_stats:
                    self.data_stats[symbol] = {}
                if timeframe not in self.data_stats[symbol]:
                    self.data_stats[symbol][timeframe] = {
                        'klines': 0,
                        'first_timestamp': None,
                        'last_timestamp': None
                    }
                
                self.data_stats[symbol][timeframe]['klines'] += len(records)
                
                # Update timestamp range
                timestamps = [r[2] for r in records]
                if timestamps:
                    min_ts = min(timestamps)
                    max_ts = max(timestamps)
                    
                    if (self.data_stats[symbol][timeframe].get('first_timestamp') is None or 
                        min_ts < self.data_stats[symbol][timeframe]['first_timestamp']):
                        self.data_stats[symbol][timeframe]['first_timestamp'] = min_ts
                        
                    if (self.data_stats[symbol][timeframe].get('last_timestamp') is None or 
                        max_ts > self.data_stats[symbol][timeframe]['last_timestamp']):
                        self.data_stats[symbol][timeframe]['last_timestamp'] = max_ts
        except Exception as e:
            self.logger.error(f"Error storing klines in database: {str(e)}")

    def get_kline(self, symbol, interval, limit=100):
        """
        Get kline data with proper caching, rate limiting and incremental updates
        
        Args:
            symbol: Trading symbol
            interval: Timeframe interval
            limit: Maximum number of candles to fetch
            
        Returns:
            Dictionary with kline data or empty dict on error
        """
        import time
        try:
            # Create cache key
            cache_key = f"{symbol}_{interval}"
            
            # Check last request time to enforce rate limiting
            current_time = time.time()
            if cache_key in self.last_request_time:
                time_since_last_request = current_time - self.last_request_time[cache_key]
                if time_since_last_request < self.REQUEST_INTERVAL:
                    wait_time = self.REQUEST_INTERVAL - time_since_last_request
                    self.logger.debug(f"Rate limiting: waiting {wait_time:.2f}s for {cache_key}")
                    time.sleep(wait_time) 
            
            # Check if we're in a backoff period
            if cache_key in self.last_error_time:
                retry_count = self.retry_counts.get(cache_key, 0)
                if retry_count > 0:
                    backoff_time = min(
                        self.REQUEST_INTERVAL * (self.BACKOFF_FACTOR ** retry_count),
                        self.MAX_RETRY_DELAY
                    )
                    time_since_error = current_time - self.last_error_time[cache_key]
                    if time_since_error < backoff_time:
                        wait_time = backoff_time - time_since_error
                        self.logger.info(f"Backing off {cache_key} for {wait_time:.2f}s (retry {retry_count})")
                        time.sleep(wait_time)
            
            # Update last request time
            self.last_request_time[cache_key] = current_time
            
            # Check if we have cached data
            end_time = int(current_time * 1000)  # Current time in ms
            
            if cache_key in self.kline_cache:
                cached_data = self.kline_cache[cache_key]
                
                # If cache is still very fresh (less than 5 seconds), return it
                if current_time - cached_data['timestamp'] < 5:
                    self.logger.debug(f"Using fresh cache for {cache_key}")
                    return cached_data['data']
                
                # Otherwise, only request data since last cached candle
                last_timestamp = self._get_latest_timestamp_from_cache(cached_data['data'])
                if last_timestamp:
                    # Request only new data since last timestamp
                    start_time = last_timestamp + 1
                    self.logger.debug(f"Requesting incremental data for {cache_key} since {start_time}")
                else:
                    # Fall back to default time range if we can't determine last timestamp
                    start_time = end_time - (limit * self._get_interval_in_ms(interval))
                    self.logger.debug(f"Using default time range for {cache_key}")
            else:
                # No cache exists, request full range
                start_time = end_time - (limit * self._get_interval_in_ms(interval))
                self.logger.debug(f"No cache for {cache_key}, requesting full data")
            
            # Make API request with proper parameters
            try:
                resp = hyperliquid_client.get_ohlcv(
                    category="linear",
                    symbol=symbol,
                    interval=str(interval),
                    limit=min(limit, self.MAX_CANDLES_PER_REQUEST)  # Enforce maximum candles per request
                )
                
                # Reset retry count on success
                self.retry_counts[cache_key] = 0
                
                # Store in database if response is valid
                if isinstance(resp, dict) and "result" in resp and "list" in resp["result"]:
                    klines = resp["result"]["list"]
                    
                    # Convert to standard format for database storage
                    db_klines = []
                    for kline in klines:
                        # Bybit format: [timestamp, open, high, low, close, volume, ...]
                        db_klines.append({
                            'timestamp': int(kline[0]),
                            'open': float(kline[1]),
                            'high': float(kline[2]),
                            'low': float(kline[3]),
                            'close': float(kline[4]),
                            'volume': float(kline[5])
                        })
                    
                    # Store in database
                    self._store_klines_in_db(symbol, interval, db_klines) 
                else:
                    # Check for rate limit or error messages
                    if isinstance(resp, dict) and "ret_msg" in resp:
                        error_msg = resp.get("ret_msg", "")
                        if "too many visits" in error_msg.lower() or "rate limit" in error_msg.lower():
                            # Handle rate limiting specifically
                            self._handle_rate_limit_error(cache_key)
                            self.logger.warning(f"Rate limit hit for {cache_key}: {error_msg}")
                        else:
                            # Other API error
                            self._handle_api_error(cache_key)
                            self.logger.warning(f"API error for {cache_key}: {error_msg}")
            except Exception as e:
                self._handle_api_error(cache_key)
                self.logger.error(f"Error making API request: {str(e)}")
            
            # Merge with existing cache if available
            if cache_key in self.kline_cache and isinstance(resp, dict):
                merged_data = self._merge_kline_data(self.kline_cache[cache_key]['data'], resp) 
                self.kline_cache[cache_key] = {
                    'data': merged_data,
                    'timestamp': current_time
                }
            elif isinstance(resp, dict):
                # Create new cache entry
                self.kline_cache[cache_key] = {
                    'data': resp,
                    'timestamp': current_time
                }
            
            # Return cached data if available, otherwise return response
            if cache_key in self.kline_cache:
                return self.kline_cache[cache_key]['data']
            elif isinstance(resp, dict):
                return resp
            else:
                return {}
                
        except Exception as e:
            self.logger.error(f"Error getting kline data: {str(e)}")
            # Return cached data if available, otherwise empty dict
            if cache_key in self.kline_cache:
                self.logger.warning(f"Returning stale cache for {cache_key} due to error")
                return self.kline_cache[cache_key]['data']
            return {}

    def _get_interval_in_ms(self, interval):
        """Convert interval string to milliseconds"""
        # Handle different interval formats
        if isinstance(interval, int) or (isinstance(interval, str) and interval.isdigit()):
            # If just a number, assume minutes
            return int(interval) * 60 * 1000
        
        # Handle string format
        if not isinstance(interval, str):
            self.logger.warning(f"Unrecognized interval format: {interval}, defaulting to 1m")
            return 60 * 1000
            
        # Extract number and unit
        if interval[-1].lower() == 'm':
            try:
                return int(interval[:-1]) * 60 * 1000
            except ValueError:
                return 60 * 1000
        elif interval[-1].lower() == 'h':
            try:
                return int(interval[:-1]) * 60 * 60 * 1000
            except ValueError:
                return 60 * 60 * 1000
        elif interval[-1].lower() == 'd':
            try:
                return int(interval[:-1]) * 24 * 60 * 60 * 1000
            except ValueError:
                return 24 * 60 * 60 * 1000
        else:
            # Default to 1 minute if format not recognized
            self.logger.warning(f"Unrecognized interval format: {interval}, defaulting to 1m")
            return 60 * 1000

    def _get_latest_timestamp_from_cache(self, cached_data):
        """Extract the latest timestamp from cached kline data"""
        try:
            if not cached_data or "result" not in cached_data or "list" not in cached_data["result"]:
                return None
            
            klines = cached_data["result"]["list"]
            if not klines:
                return None
            
            # Find the latest timestamp in the klines
            # Note: Assuming timestamp is the first element in each kline
            timestamps = [int(kline[0]) for kline in klines]
            return max(timestamps)
        except Exception as e:
            self.logger.error(f"Error getting latest timestamp from cache: {str(e)}")
            return None

    def _merge_kline_data(self, old_data, new_data):
        """Merge old and new kline data, removing duplicates and handling edge cases"""
        try:
            if not old_data or "result" not in old_data or "list" not in old_data["result"]:
                return new_data
            
            if not new_data or "result" not in new_data or "list" not in new_data["result"]:
                return old_data
            
            old_klines = old_data["result"]["list"]
            new_klines = new_data["result"]["list"]
            
            # If no new data, return old data
            if not new_klines:
                return old_data
                
            # If no old data, return new data
            if not old_klines:
                return new_data
            
            # Create a dictionary of klines by timestamp for easy lookup
            klines_dict = {kline[0]: kline for kline in old_klines}
            
            # Add new klines, overwriting any with same timestamp
            for kline in new_klines:
                klines_dict[kline[0]] = kline
            
            # Convert back to list and sort by timestamp
            merged_klines = list(klines_dict.values())
            merged_klines.sort(key=lambda x: int(x[0]))
            
            # Limit the number of klines to prevent excessive memory usage
            if len(merged_klines) > 1000:
                merged_klines = merged_klines[-1000:]
            
            # Create new result object
            merged_data = copy.deepcopy(new_data)
            merged_data["result"]["list"] = merged_klines
            
            return merged_data
        except Exception as e:
            self.logger.error(f"Error merging kline data: {str(e)}")
            # If merge fails, return the new data as a fallback
            return new_data

    def get_historical_klines(self, symbol, timeframe, start_time=None, end_time=None, limit=1000):
        """
        Retrieve historical kline data from database
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe (e.g., '1m', '1h')
            start_time: Start timestamp (milliseconds)
            end_time: End timestamp (milliseconds)
            limit: Maximum number of records to return
            
        Returns:
            List of kline dictionaries
        """
        if not self.conn:
            return []
            
        try:
            with self.data_lock:
                query = "SELECT * FROM klines WHERE symbol = ? AND timeframe = ?"
                params = [symbol, timeframe]
                
                if start_time:
                    query += " AND timestamp >= ?"
                    params.append(int(start_time))
                    
                if end_time:
                    query += " AND timestamp <= ?"
                    params.append(int(end_time))
                    
                query += " ORDER BY timestamp DESC LIMIT ?"
                params.append(limit)
                
                self.cursor.execute(query, params)
                rows = self.cursor.fetchall()
                
                # Convert to list of dictionaries
                result = []
                for row in rows:
                    result.append({
                        'symbol': row[0],
                        'timeframe': row[1],
                        'timestamp': row[2],
                        'open': row[3],
                        'high': row[4],
                        'low': row[5],
                        'close': row[6],
                        'volume': row[7]
                    })
                    
                return result
        except Exception as e:
            self.logger.error(f"Error retrieving historical klines: {str(e)}")
            return []

    def get_historical_ticks(self, symbol, start_time=None, end_time=None, limit=1000):
        """
        Retrieve historical tick data from database
        
        Args:
            symbol: Trading symbol
            start_time: Start timestamp (milliseconds)
            end_time: End timestamp (milliseconds)
            limit: Maximum number of records to return
            
        Returns:
            List of tick dictionaries
        """
        if not self.conn:
            return []
            
        try:
            with self.data_lock:
                query = "SELECT * FROM ticks WHERE symbol = ?"
                params = [symbol]
                
                if start_time:
                    query += " AND timestamp >= ?"
                    params.append(int(start_time))
                    
                if end_time:
                    query += " AND timestamp <= ?"
                    params.append(int(end_time))
                    
                query += " ORDER BY timestamp DESC LIMIT ?"
                params.append(limit)
                
                self.cursor.execute(query, params)
                rows = self.cursor.fetchall()
                
                # Convert to list of dictionaries
                result = []
                for row in rows:
                    result.append({
                        'symbol': row[0],
                        'timestamp': row[1],
                        'price': row[2],
                        'volume': row[3],
                        'side': row[4]
                    })
                    
                return result
        except Exception as e:
            self.logger.error(f"Error retrieving historical ticks: {str(e)}")
            return []

    def _update_timeframe_windows(self, symbol, tick):
        """Update timeframe windows with new tick data"""
        # Initialize symbol timeframe windows if needed
        if symbol not in self.timeframe_windows:
            self.timeframe_windows[symbol] = {}
            
        # Update each timeframe window
        for timeframe, seconds in self.timeframe_windows.items():
            # Initialize timeframe window if needed
            if timeframe not in self.timeframe_windows[symbol]:
                self.timeframe_windows[symbol][timeframe] = {
                    'start_time': None,
                    'end_time': None,
                    'ticks': []
                }
                
            window = self.timeframe_windows[symbol][timeframe]
            
            # Initialize window if empty
            if window['start_time'] is None:
                window['start_time'] = tick['timestamp']
                window['end_time'] = tick['timestamp'] + seconds
                window['ticks'].append(tick)
            else:
                # Add tick to current window or start new window
                if tick['timestamp'] < window['end_time']:
                    window['ticks'].append(tick)
                else:
                    # Complete current window and start new one
                    self._process_completed_window(symbol, timeframe, window)
                    window['start_time'] = tick['timestamp']
                    window['end_time'] = tick['timestamp'] + seconds
                    window['ticks'] = [tick]
                    
    def _process_completed_window(self, symbol, timeframe, window):
        """Process a completed timeframe window"""
        # Skip if no ticks in window
        if not window['ticks']:
            return
            
        try:
            # Calculate OHLCV from ticks
            prices = [t['price'] for t in window['ticks']]
            volumes = [t['volume'] for t in window['ticks']]
            
            ohlcv = {
                'timestamp': window['start_time'],
                'open': prices[0],
                'high': max(prices),
                'low': min(prices),
                'close': prices[-1],
                'volume': sum(volumes)
            }
            
            # Store in database
            self._store_klines_in_db(symbol, timeframe, [ohlcv])
            
            # Compare with broker's OHLCV if available
            broker_ohlcv = self._get_broker_ohlcv(symbol, timeframe, window['start_time'])
            
            if broker_ohlcv:
                self._analyze_discrepancies(ohlcv, broker_ohlcv)
        except Exception as e:
            self.logger.error(f"Error processing completed window: {str(e)}")
            
    def _analyze_discrepancies(self, our_ohlcv, broker_ohlcv):
        """Analyze discrepancies between our OHLCV and broker's OHLCV"""
        try:
            # Track discrepancies for ML training
            discrepancies = {
                'price_diff': abs(our_ohlcv['close'] - broker_ohlcv['close']),
                'volume_diff': abs(our_ohlcv['volume'] - broker_ohlcv['volume']),
                'timestamp': our_ohlcv['timestamp']
            }
            
            # Save for ML training
            self._save_discrepancy_data(discrepancies)
            
            # Train discrepancy model if we have enough data
            self._train_discrepancy_model()
        except Exception as e:
            self.logger.error(f"Error analyzing discrepancies: {str(e)}")

    def _get_broker_ohlcv(self, symbol, timeframe, timestamp):
        """Get broker's OHLCV data for validation"""
        try:
            # Convert timestamp to broker's format
            start_time = timestamp * 1000  # Convert to milliseconds
            end_time = (timestamp + self.timeframe_windows[timeframe]) * 1000
            
            # Get broker's kline data
            klines = self._get_broker_klines(symbol, timeframe, start_time, end_time)
            
            if klines and len(klines) > 0:
                return {
                    'timestamp': timestamp,
                    'open': klines[0]['open'],
                    'high': klines[0]['high'],
                    'low': klines[0]['low'],
                    'close': klines[0]['close'],
                    'volume': klines[0]['volume']
                }
            return None
        except Exception as e:
            self.logger.error(f"Error getting broker OHLCV: {str(e)}")
            return None

    def _get_broker_klines(self, symbol, timeframe, start_time, end_time):
        """Get broker's kline data"""
        try:
            # Convert timeframe to broker format
            broker_timeframe = self._convert_timeframe(timeframe)
            
            # Get klines with specific time range
            klines = self.broker_client.get_kline(
                category="linear",
                symbol=symbol,
                interval=str(broker_timeframe),
                startTime=start_time,
                endTime=end_time,
                limit=1  # We only need one candle for validation
            )
            
            # Process response
            if isinstance(klines, dict) and "result" in klines and "list" in klines["result"]:
                result = []
                for kline in klines["result"]["list"]:
                    # Bybit format: [timestamp, open, high, low, close, volume, ...]
                    result.append({
                        'timestamp': int(kline[0]),
                        'open': float(kline[1]),
                        'high': float(kline[2]),
                        'low': float(kline[3]),
                        'close': float(kline[4]),
                        'volume': float(kline[5])
                    })
                return result
            return []
        except Exception as e:
            self.logger.error(f"Error getting broker klines: {str(e)}")
            return []

    def _convert_timeframe(self, timeframe):
        """Convert our timeframe format to broker's format"""
        timeframe_map = {
            '1m': '1',
            '5m': '5',
            '15m': '15',
            '1h': '60',
            '4h': '240',
            'D1': 'D'
        }
        return timeframe_map.get(timeframe, timeframe)

    def _save_discrepancy_data(self, discrepancies):
        """Save discrepancy data for ML training"""
        try:
            # Create directory if it doesn't exist
            os.makedirs('discrepancy_data', exist_ok=True)
            
            # Save to file
            with open('discrepancy_data/discrepancy_data.json', 'a') as f:
                json.dump(discrepancies, f)
                f.write('\n')
                
            # Add to ML training data
            self.ml_training_data.append(discrepancies)
            
            # Limit training data size
            if len(self.ml_training_data) > self.MIN_TRAINING_SAMPLES * 2:
                self.ml_training_data = self.ml_training_data[-self.MIN_TRAINING_SAMPLES:]
        except Exception as e:
            self.logger.error(f"Error saving discrepancy data: {str(e)}")

    def _train_discrepancy_model(self):
        """Train ML model to predict discrepancies"""
        if len(self.ml_training_data) < self.MIN_TRAINING_SAMPLES:
            self.logger.info("Not enough samples to train discrepancy model.")
            return

        try:
            # Prepare training data
            X = []
            y = []
            for data in self.ml_training_data:
                try:
                    features = [
                        data['timestamp'] % 86400,
                        data['volume_diff']
                    ]
                    X.append(features)
                    y.append(data['price_diff'])
                except KeyError as ke:
                    self.logger.warning(f"Missing key in training data: {ke}")

            # --- Add this check ---
            if not X or not y:
                self.logger.warning("No valid training data for discrepancy model after processing.")
                return

            if not hasattr(self, 'discrepancy_model') or self.discrepancy_model is None:
                from sklearn.ensemble import GradientBoostingRegressor
                self.discrepancy_model = GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=3,
                    random_state=42
                )

            self.discrepancy_model.fit(X, y)

            # Optionally log model performance
            score = self.discrepancy_model.score(X, y)
            self.logger.info(f"Trained discrepancy model on {len(X)} samples | R2: {score:.3f}")

            # Save model
            import joblib
            joblib.dump(self.discrepancy_model, 'models/discrepancy_model.pkl')

        except Exception as e:
            self.logger.error(f"Error training discrepancy model: {str(e)}")

    def predict_discrepancy(self, timestamp, volume_diff):
        """Predict price discrepancy using trained model"""
        try:
            features = [timestamp % 86400, volume_diff]
            return self.discrepancy_model.predict([features])[0]
        except Exception as e:
            self.logger.error(f"Error predicting discrepancy: {str(e)}")
            return 0.0

    def import_historical_data(self, source_path, symbols=None, start_date=None, end_date=None):
        """
        Import historical data from previous system (MT5 or other sources)
        
        Args:
            source_path: Path to historical data files
            symbols: List of symbols to import (None for all)
            start_date: Start date for import (None for all)
            end_date: End date for import (None for all)
            
        Returns:
            Dictionary with import results
        """
        self.logger.info(f"Starting historical data import from {source_path}")
        
        try:
            # Track import progress
            total_files = 0
            imported_files = 0
            
            # Determine file format and process accordingly
            if os.path.isdir(source_path):
                # Directory with CSV or JSON files
                for root, _, files in os.walk(source_path):
                    for file in files:
                        if file.endswith('.csv') or file.endswith('.json'):
                            file_path = os.path.join(root, file)
                            total_files += 1
                            
                            # Extract symbol and timeframe from filename
                            file_info = self._parse_filename(file)
                            
                            # Skip if not in requested symbols
                            if symbols and file_info['symbol'] not in symbols:
                                continue
                                
                            # Import based on file type
                            if file.endswith('.csv'):
                                success = self._import_csv(file_path, file_info, start_date, end_date)
                            else:
                                success = self._import_json(file_path, file_info, start_date, end_date)
                                
                            if success:
                                imported_files += 1
            else:
                # Single file import
                file_info = self._parse_filename(os.path.basename(source_path))
                
                if source_path.endswith('.csv'):
                    success = self._import_csv(source_path, file_info, start_date, end_date)
                else:
                    success = self._import_json(source_path, file_info, start_date, end_date)
                    
                if success:
                    imported_files = 1
                total_files = 1
            
            self.logger.info(f"Historical data import completed: {imported_files}/{total_files} files imported")
            return {
                'success': True,
                'imported_files': imported_files,
                'total_files': total_files
            }
            
        except Exception as e:
            self.logger.error(f"Error importing historical data: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _parse_filename(self, filename):
        """Extract symbol and timeframe information from filename"""
        # Handle different filename formats
        # Example: BTCUSDT_1h.csv, ETHUSDT_D1.json, etc.
        try:
            base = os.path.splitext(filename)[0]
            parts = base.split('_')
            
            if len(parts) >= 2:
                symbol = parts[0]
                timeframe = parts[1]
            else:
                # Default values if parsing fails
                symbol = base
                timeframe = '1m'
                
            return {
                'symbol': symbol,
                'timeframe': timeframe
            }
        except Exception:
            return {
                'symbol': 'unknown',
                'timeframe': '1m'
            }
    
    def _import_csv(self, file_path, file_info, start_date, end_date):
        """Import data from CSV file"""
        try:
            import pandas as pd
            
            # Read CSV file
            df = pd.read_csv(file_path)
            
            # Convert timestamp if needed
            if 'timestamp' in df.columns and isinstance(df['timestamp'].iloc[0], str):
                df['timestamp'] = pd.to_datetime(df['timestamp']).astype(int) // 10**6
            
            # Filter by date range if specified
            if start_date or end_date:
                if 'timestamp' in df.columns:
                    if start_date:
                        start_ts = int(datetime.fromisoformat(start_date).timestamp() * 1000)
                        df = df[df['timestamp'] >= start_ts]
                    if end_date:
                        end_ts = int(datetime.fromisoformat(end_date).timestamp() * 1000)
                        df = df[df['timestamp'] <= end_ts]
            
            # Determine data type (klines, ticks, etc.)
            if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
                # This is OHLCV data
                self._store_klines_in_db(file_info['symbol'], file_info['timeframe'], df.to_dict('records'))
                self.logger.info(f"Imported {len(df)} OHLCV records from {file_path}")
            elif all(col in df.columns for col in ['price', 'volume']):
                # This is tick data
                records = []
                for _, row in df.iterrows():
                    records.append({
                        'timestamp': int(row['timestamp']),
                        'price': float(row['price']),
                        'volume': float(row['volume']),
                        'side': str(row['side']) if 'side' in row else 'unknown'
                    })
                
                # Store ticks in database
                for tick in records:
                    self._store_tick_in_db(file_info['symbol'], tick)
                
                self.logger.info(f"Imported {len(df)} tick records from {file_path}")
            
            return True
        except Exception as e:
            self.logger.error(f"Error importing CSV {file_path}: {str(e)}")
            return False
    
    def _import_json(self, file_path, file_info, start_date, end_date):
        """Import data from JSON file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Convert to DataFrame for easier processing
            import pandas as pd
            
            # Handle different JSON formats
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict) and 'data' in data:
                df = pd.DataFrame(data['data'])
            else:
                # Try to flatten nested structure
                flattened = []
                for key, value in data.items():
                    if isinstance(value, dict):
                        value['timestamp'] = key
                        flattened.append(value)
                    elif isinstance(value, list):
                        for item in value:
                            if isinstance(item, dict):
                                item['timestamp'] = key
                                flattened.append(item)
                
                df = pd.DataFrame(flattened)
            
            # Filter by date range if specified
            if start_date or end_date:
                if 'timestamp' in df.columns:
                    if start_date:
                        start_ts = int(datetime.fromisoformat(start_date).timestamp() * 1000)
                        df = df[df['timestamp'] >= start_ts]
                    if end_date:
                        end_ts = int(datetime.fromisoformat(end_date).timestamp() * 1000)
                        df = df[df['timestamp'] <= end_ts]
            
            # Determine data type and store
            if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
                # This is OHLCV data
                self._store_klines_in_db(file_info['symbol'], file_info['timeframe'], df.to_dict('records'))
                self.logger.info(f"Imported {len(df)} OHLCV records from {file_path}")
            elif all(col in df.columns for col in ['price', 'volume']):
                # This is tick data
                records = []
                for _, row in df.iterrows():
                    records.append({
                        'timestamp': int(row['timestamp']),
                        'price': float(row['price']),
                        'volume': float(row['volume']),
                        'side': str(row['side']) if 'side' in row else 'unknown'
                    })
                
                # Store ticks in database
                for tick in records:
                    self._store_tick_in_db(file_info['symbol'], tick)
                
                self.logger.info(f"Imported {len(df)} tick records from {file_path}")
            
            return True
        except Exception as e:
            self.logger.error(f"Error importing JSON {file_path}: {str(e)}")
            return False

    def sync_with_api(self, symbols, timeframes, days_back=30):
        """
        Sync historical data with Bybit API to fill gaps
        
        Args:
            symbols: List of symbols to sync
            timeframes: List of timeframes to sync
            days_back: Number of days to look back
            
        Returns:
            Dictionary with sync results
        """
        if not self.broker_client:
            self.logger.error("Cannot sync with API: broker client not connected")
            return {'success': False, 'error': 'Broker client not connected'}
            
        self.logger.info(f"Starting API sync for {len(symbols)} symbols, {len(timeframes)} timeframes")
        
        results = {
            'success': 0,
            'failed': 0,
            'symbols': {}
        }
        
        for symbol in symbols:
            results['symbols'][symbol] = {'timeframes': {}}
            
            for timeframe in timeframes:
                try:
                    # Get last timestamp from database
                    last_data = self.get_historical_klines(symbol, timeframe, limit=1)
                    
                    if last_data:
                        last_timestamp = last_data[0]['timestamp']
                    else:
                        # If no data, go back days_back days
                        last_timestamp = int((datetime.now() - timedelta(days=days_back)).timestamp() * 1000)
                    
                    # Get current time
                    current_time = int(datetime.now().timestamp() * 1000)
                    
                    # Fetch data from API in chunks to respect rate limits
                    chunk_size = self.MAX_CANDLES_PER_REQUEST
                    chunk_start = last_timestamp
                    total_records = 0
                    
                    while chunk_start < current_time:
                        chunk_end = min(current_time, chunk_start + (chunk_size * self._get_interval_in_ms(timeframe)))
                        
                        # Fetch chunk
                        resp = hyperliquid_client.get_ohlcv(
                            category="linear",
                            symbol=symbol,
                            interval=str(self._convert_timeframe(timeframe)),
                            startTime=chunk_start,
                            endTime=chunk_end,
                            limit=chunk_size
                        )
                        
                        # Process response
                        if isinstance(resp, dict) and "result" in resp and "list" in resp["result"]:
                            klines = resp["result"]["list"]
                            
                            # Convert to standard format
                            records = []
                            for kline in klines:
                                # Bybit format: [timestamp, open, high, low, close, volume, ...]
                                records.append({
                                    'timestamp': int(kline[0]),
                                    'open': float(kline[1]),
                                    'high': float(kline[2]),
                                    'low': float(kline[3]),
                                    'close': float(kline[4]),
                                    'volume': float(kline[5])
                                })
                            
                            # Store in database
                            self._store_klines_in_db(symbol, timeframe, records)
                            
                            total_records += len(records)
                            
                            # Update chunk start for next iteration
                            if records:
                                chunk_start = max(chunk_start + 1, records[-1]['timestamp'] + 1)
                            else:
                                # No records returned, move forward
                                chunk_start = chunk_end + 1
                        else:
                            # Error or no data, move forward
                            chunk_start = chunk_end + 1
                        
                        # Rate limiting
                        time.sleep(self.REQUEST_INTERVAL)
                    
                    results['symbols'][symbol]['timeframes'][timeframe] = {
                        'success': True,
                        'records': total_records
                    }
                    results['success'] += 1
                    
                    self.logger.info(f"Synced {total_records} records for {symbol} {timeframe}")
                        
                except Exception as e:
                    self.logger.error(f"Error syncing {symbol} {timeframe}: {str(e)}")
                    results['symbols'][symbol]['timeframes'][timeframe] = {
                        'success': False,
                        'error': str(e)
                    }
                    results['failed'] += 1
        
        self.logger.info(f"API sync completed: {results['success']} successful, {results['failed']} failed")
        return results

    def get_data_stats(self):
        """Get statistics about stored data"""
        if not self.conn:
            return {'error': 'Database not connected'}
            
        try:
            with self.data_lock:
                # Get overall database stats
                self.cursor.execute("SELECT COUNT(*) FROM klines")
                total_klines = self.cursor.fetchone()[0]
                
                self.cursor.execute("SELECT COUNT(*) FROM ticks")
                total_ticks = self.cursor.fetchone()[0]
                
                # Get symbol-specific stats
                self.cursor.execute("SELECT symbol, COUNT(*) FROM klines GROUP BY symbol")
                symbol_klines = {row[0]: row[1] for row in self.cursor.fetchall()}
                
                self.cursor.execute("SELECT symbol, COUNT(*) FROM ticks GROUP BY symbol")
                symbol_ticks = {row[0]: row[1] for row in self.cursor.fetchall()}
                
                # Get timeframe stats
                self.cursor.execute("SELECT symbol, timeframe, COUNT(*) FROM klines GROUP BY symbol, timeframe")
                timeframe_stats = {}
                for row in self.cursor.fetchall():
                    symbol, timeframe, count = row
                    if symbol not in timeframe_stats:
                        timeframe_stats[symbol] = {}
                    timeframe_stats[symbol][timeframe] = count
                
                # Calculate date ranges
                self.cursor.execute("SELECT symbol, timeframe, MIN(timestamp), MAX(timestamp) FROM klines GROUP BY symbol, timeframe")
                date_ranges = {}
                for row in self.cursor.fetchall():
                    symbol, timeframe, min_ts, max_ts = row
                    if symbol not in date_ranges:
                        date_ranges[symbol] = {}
                    date_ranges[symbol][timeframe] = {
                        'first': datetime.fromtimestamp(min_ts/1000).isoformat() if min_ts else None,
                        'last': datetime.fromtimestamp(max_ts/1000).isoformat() if max_ts else None
                    }
                
                # Combine all stats
                return {
                    'total': {
                        'klines': total_klines,
                        'ticks': total_ticks
                    },
                    'symbols': {
                        symbol: {
                            'klines': symbol_klines.get(symbol, 0),
                            'ticks': symbol_ticks.get(symbol, 0),
                            'timeframes': timeframe_stats.get(symbol, {}),
                            'date_ranges': date_ranges.get(symbol, {})
                        } for symbol in set(list(symbol_klines.keys()) + list(symbol_ticks.keys()))
                    }
                }
                
        except Exception as e:
            self.logger.error(f"Error getting data stats: {str(e)}")
            return {
                'error': str(e)
            }

    def export_data(self, symbol, timeframe=None, start_time=None, end_time=None, format='csv'):
        """
        Export data to file
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe (None for tick data)
            start_time: Start timestamp
            end_time: End timestamp
            format: Export format ('csv' or 'json')
            
        Returns:
            Path to exported file
        """
        try:
            # Create export directory
            export_dir = os.path.join('historical_data', 'exports')
            os.makedirs(export_dir, exist_ok=True)
            
            # Generate filename
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            if timeframe:
                filename = f"{symbol}_{timeframe}_{timestamp}"
                data = self.get_historical_klines(symbol, timeframe, start_time, end_time, limit=100000)
            else:
                filename = f"{symbol}_ticks_{timestamp}"
                data = self.get_historical_ticks(symbol, start_time, end_time, limit=100000)
            
            # Export based on format
            if format.lower() == 'csv':
                filepath = os.path.join(export_dir, f"{filename}.csv")
                
                import pandas as pd
                df = pd.DataFrame(data)
                df.to_csv(filepath, index=False)
            else:
                filepath = os.path.join(export_dir, f"{filename}.json")
                
                with open(filepath, 'w') as f:
                    json.dump(data, f, indent=2)
            
            self.logger.info(f"Data exported to {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"Error exporting data: {str(e)}")
            return None

    def cleanup(self):
        """Close database connection and perform cleanup"""
        try:
            if hasattr(self, 'conn') and self.conn:
                self.conn.close()
                self.logger.info("Database connection closed")
        except Exception as e:
            self.logger.error(f"Error during cleanup: {str(e)}")

class DataPipeline:
    """
    Manages data flow between Bybit API, local storage, and ML components.
    Handles historical data import, storage, and retrieval.
    """
    def __init__(self, data_dir='historical_data', ml_dir='ml_models'):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info("Initializing Data Pipeline")
        
        # Create directories
        self.data_dir = data_dir
        self.ml_dir = ml_dir
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(ml_dir, exist_ok=True)
        os.makedirs(os.path.join(data_dir, 'klines'), exist_ok=True)
        os.makedirs(os.path.join(data_dir, 'ticks'), exist_ok=True)
        os.makedirs(os.path.join(data_dir, 'order_books'), exist_ok=True)
        
        # Initialize components
        self.tick_collector = None
        self.ml_enhancement = None
        self.broker_client = None
        
        # Data storage containers
        self.symbol_data = {}
        self.historical_data = {}
        self.data_stats = {}
        
        # Migration tracking
        self.migration_status = {}
        self.last_sync_time = {}
        
        # Initialize database connection
        self._init_database()
        
        self.logger.info("Data Pipeline initialized")
    
    def _init_database(self):
        """Initialize SQLite database for historical data storage"""
        try:
            import sqlite3
            self.db_path = os.path.join(self.data_dir, 'historical_data.db')
            self.conn = sqlite3.connect(self.db_path)
            self.cursor = self.conn.cursor()
            
            # Create tables if they don't exist
            self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS klines (
                symbol TEXT,
                timeframe TEXT,
                timestamp INTEGER,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                PRIMARY KEY (symbol, timeframe, timestamp)
            )
            ''')
            
            self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS ticks (
                symbol TEXT,
                timestamp INTEGER,
                price REAL,
                volume REAL,
                side TEXT,
                PRIMARY KEY (symbol, timestamp)
            )
            ''')
            
            self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS ml_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                timestamp INTEGER,
                features TEXT,
                label REAL,
                prediction REAL,
                accuracy REAL
            )
            ''')
            
            self.cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_klines_symbol_time ON klines (symbol, timeframe, timestamp)
            ''')
            
            self.cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_ticks_symbol_time ON ticks (symbol, timestamp)
            ''')
            
            self.conn.commit()
            self.logger.info("Database initialized successfully")
        except Exception as e:
            self.logger.error(f"Database initialization error: {str(e)}")
    
    def connect_components(self, tick_collector, ml_enhancement, broker_client):
        """Connect the data pipeline to other system components"""
        self.tick_collector = tick_collector
        self.ml_enhancement = ml_enhancement
        self.broker_client = broker_client
        self.logger.info("Components connected to data pipeline")
    
    def import_historical_data(self, source_path, symbols=None, start_date=None, end_date=None):
        """
        Import historical data from previous system (MT5 or other sources)
        
        Args:
            source_path: Path to historical data files
            symbols: List of symbols to import (None for all)
            start_date: Start date for import (None for all)
            end_date: End date for import (None for all)
        """
        self.logger.info(f"Starting historical data import from {source_path}")
        
        try:
            # Track import progress
            total_files = 0
            imported_files = 0
            
            # Determine file format and process accordingly
            if os.path.isdir(source_path):
                # Directory with CSV or JSON files
                for root, _, files in os.walk(source_path):
                    for file in files:
                        if file.endswith('.csv') or file.endswith('.json'):
                            file_path = os.path.join(root, file)
                            total_files += 1
                            
                            # Extract symbol and timeframe from filename
                            file_info = self._parse_filename(file)
                            
                            # Skip if not in requested symbols
                            if symbols and file_info['symbol'] not in symbols:
                                continue
                                
                            # Import based on file type
                            if file.endswith('.csv'):
                                success = self._import_csv(file_path, file_info, start_date, end_date)
                            else:
                                success = self._import_json(file_path, file_info, start_date, end_date)
                                
                            if success:
                                imported_files += 1
            else:
                # Single file import
                file_info = self._parse_filename(os.path.basename(source_path))
                
                if source_path.endswith('.csv'):
                    success = self._import_csv(source_path, file_info, start_date, end_date)
                else:
                    success = self._import_json(source_path, file_info, start_date, end_date)
                    
                if success:
                    imported_files = 1
                total_files = 1
            
            # Update migration status
            self.migration_status['last_import'] = {
                'timestamp': datetime.now().isoformat(),
                'source': source_path,
                'total_files': total_files,
                'imported_files': imported_files,
                'symbols': symbols,
                'start_date': start_date,
                'end_date': end_date
            }
            
            self.logger.info(f"Historical data import completed: {imported_files}/{total_files} files imported")
            return {
                'success': True,
                'imported_files': imported_files,
                'total_files': total_files
            }
            
        except Exception as e:
            self.logger.error(f"Error importing historical data: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _parse_filename(self, filename):
        """Extract symbol and timeframe information from filename"""
        # Handle different filename formats
        # Example: BTCUSDT_1h.csv, ETHUSDT_D1.json, etc.
        try:
            base = os.path.splitext(filename)[0]
            parts = base.split('_')
            
            if len(parts) >= 2:
                symbol = parts[0]
                timeframe = parts[1]
            else:
                # Default values if parsing fails
                symbol = base
                timeframe = '1m'
                
            return {
                'symbol': symbol,
                'timeframe': timeframe
            }
        except Exception:
            return {
                'symbol': 'unknown',
                'timeframe': '1m'
            }
    
    def _import_csv(self, file_path, file_info, start_date, end_date):
        """Import data from CSV file"""
        try:
            import pandas as pd
            
            # Read CSV file
            df = pd.read_csv(file_path)
            
            # Convert timestamp if needed
            if 'timestamp' in df.columns and isinstance(df['timestamp'].iloc[0], str):
                df['timestamp'] = pd.to_datetime(df['timestamp']).astype(int) // 10**6
            
            # Filter by date range if specified
            if start_date or end_date:
                if 'timestamp' in df.columns:
                    if start_date:
                        start_ts = int(datetime.fromisoformat(start_date).timestamp() * 1000)
                        df = df[df['timestamp'] >= start_ts]
                    if end_date:
                        end_ts = int(datetime.fromisoformat(end_date).timestamp() * 1000)
                        df = df[df['timestamp'] <= end_ts]
            
            # Determine data type (klines, ticks, etc.)
            if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
                # This is OHLCV data
                self._store_klines(df, file_info['symbol'], file_info['timeframe'])
            elif all(col in df.columns for col in ['price', 'volume']):
                # This is tick data
                self._store_ticks(df, file_info['symbol'])
            
            return True
        except Exception as e:
            self.logger.error(f"Error importing CSV {file_path}: {str(e)}")
            return False
    
    def _import_json(self, file_path, file_info, start_date, end_date):
        """Import data from JSON file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Convert to DataFrame for easier processing
            import pandas as pd
            
            # Handle different JSON formats
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict) and 'data' in data:
                df = pd.DataFrame(data['data'])
            else:
                # Try to flatten nested structure
                flattened = []
                for key, value in data.items():
                    if isinstance(value, dict):
                        value['timestamp'] = key
                        flattened.append(value)
                    elif isinstance(value, list):
                        for item in value:
                            if isinstance(item, dict):
                                item['timestamp'] = key
                                flattened.append(item)
                
                df = pd.DataFrame(flattened)
            
            # Filter by date range if specified
            if start_date or end_date:
                if 'timestamp' in df.columns:
                    if start_date:
                        start_ts = int(datetime.fromisoformat(start_date).timestamp() * 1000)
                        df = df[df['timestamp'] >= start_ts]
                    if end_date:
                        end_ts = int(datetime.fromisoformat(end_date).timestamp() * 1000)
                        df = df[df['timestamp'] <= end_ts]
            
            # Determine data type and store
            if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
                # This is OHLCV data
                self._store_klines(df, file_info['symbol'], file_info['timeframe'])
            elif all(col in df.columns for col in ['price', 'volume']):
                # This is tick data
                self._store_ticks(df, file_info['symbol'])
            
            return True
        except Exception as e:
            self.logger.error(f"Error importing JSON {file_path}: {str(e)}")
            return False
    
    def _store_klines(self, df, symbol, timeframe):
        """Store kline data in database"""
        try:
            # Prepare data for insertion
            records = []
            for _, row in df.iterrows():
                record = (
                    symbol,
                    timeframe,
                    int(row['timestamp']),
                    float(row['open']),
                    float(row['high']),
                    float(row['low']),
                    float(row['close']),
                    float(row['volume']) if 'volume' in row else 0.0
                )
                records.append(record)
            
            # Batch insert
            self.cursor.executemany(
                '''
                INSERT OR REPLACE INTO klines 
                (symbol, timeframe, timestamp, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''',
                records
            )
            self.conn.commit()
            
            # Update stats
            if symbol not in self.data_stats:
                self.data_stats[symbol] = {}
            if timeframe not in self.data_stats[symbol]:
                self.data_stats[symbol][timeframe] = {
                    'klines': 0,
                    'first_timestamp': None,
                    'last_timestamp': None
                }
            
            self.data_stats[symbol][timeframe]['klines'] += len(records)
            
            # Update timestamp range
            timestamps = [r[2] for r in records]
            if timestamps:
                min_ts = min(timestamps)
                max_ts = max(timestamps)
                
                if (self.data_stats[symbol][timeframe]['first_timestamp'] is None or 
                    min_ts < self.data_stats[symbol][timeframe]['first_timestamp']):
                    self.data_stats[symbol][timeframe]['first_timestamp'] = min_ts
                    
                if (self.data_stats[symbol][timeframe]['last_timestamp'] is None or 
                    max_ts > self.data_stats[symbol][timeframe]['last_timestamp']):
                    self.data_stats[symbol][timeframe]['last_timestamp'] = max_ts
            
            return True
        except Exception as e:
            self.logger.error(f"Error storing klines for {symbol} {timeframe}: {str(e)}")
            return False
    
    def _store_ticks(self, df, symbol):
        """Store tick data in database"""
        try:
            # Prepare data for insertion
            records = []
            for _, row in df.iterrows():
                record = (
                    symbol,
                    int(row['timestamp']),
                    float(row['price']),
                    float(row['volume']) if 'volume' in row else 0.0,
                    str(row['side']) if 'side' in row else 'unknown'
                )
                records.append(record)
            
            # Batch insert
            self.cursor.executemany(
                '''
                INSERT OR REPLACE INTO ticks 
                (symbol, timestamp, price, volume, side)
                VALUES (?, ?, ?, ?, ?)
                ''',
                records
            )
            self.conn.commit()
            
            # Update stats
            if symbol not in self.data_stats:
                self.data_stats[symbol] = {'ticks': 0}
            if 'ticks' not in self.data_stats[symbol]:
                self.data_stats[symbol]['ticks'] = 0
                
            self.data_stats[symbol]['ticks'] += len(records)
            
            return True
        except Exception as e:
            self.logger.error(f"Error storing ticks for {symbol}: {str(e)}")
            return False
    
    def get_historical_klines(self, symbol, timeframe, start_time=None, end_time=None, limit=1000):
        """
        Retrieve historical kline data from database
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe (e.g., '1m', '1h')
            start_time: Start timestamp (milliseconds)
            end_time: End timestamp (milliseconds)
            limit: Maximum number of records to return
            
        Returns:
            List of kline dictionaries
        """
        try:
            query = "SELECT * FROM klines WHERE symbol = ? AND timeframe = ?"
            params = [symbol, timeframe]
            
            if start_time:
                query += " AND timestamp >= ?"
                params.append(int(start_time))
                
            if end_time:
                query += " AND timestamp <= ?"
                params.append(int(end_time))
                
            query += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)
            
            self.cursor.execute(query, params)
            rows = self.cursor.fetchall()
            
            # Convert to list of dictionaries
            result = []
            for row in rows:
                result.append({
                    'symbol': row[0],
                    'timeframe': row[1],
                    'timestamp': row[2],
                    'open': row[3],
                    'high': row[4],
                    'low': row[5],
                    'close': row[6],
                    'volume': row[7]
                })
                
            return result
        except Exception as e:
            self.logger.error(f"Error retrieving historical klines: {str(e)}")
            return []
    
    def get_historical_ticks(self, symbol, start_time=None, end_time=None, limit=1000):
        """
        Retrieve historical tick data from database
        
        Args:
            symbol: Trading symbol
            start_time: Start timestamp (milliseconds)
            end_time: End timestamp (milliseconds)
            limit: Maximum number of records to return
            
        Returns:
            List of tick dictionaries
        """
        try:
            query = "SELECT * FROM ticks WHERE symbol = ?"
            params = [symbol]
            
            if start_time:
                query += " AND timestamp >= ?"
                params.append(int(start_time))
                
            if end_time:
                query += " AND timestamp <= ?"
                params.append(int(end_time))
                
            query += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)
            
            self.cursor.execute(query, params)
            rows = self.cursor.fetchall()
            
            # Convert to list of dictionaries
            result = []
            for row in rows:
                result.append({
                    'symbol': row[0],
                    'timestamp': row[1],
                    'price': row[2],
                    'volume': row[3],
                    'side': row[4]
                })
                
            return result
        except Exception as e:
            self.logger.error(f"Error retrieving historical ticks: {str(e)}")
            return []
    
    
    def store_ml_data(self, symbol, features, label, prediction=None, accuracy=None):
        """
        Store ML training data for future use

        Args:
            symbol: Trading symbol
            features: Feature dictionary
            label: Actual outcome
            prediction: Model prediction (if available)
            accuracy: Prediction accuracy (if available)
        """
        try:
            # Ensure all required features are present
            required_features = {
                'price_features': [
                    'open', 'high', 'low', 'close', 'volume',
                    'symbol_numeric', 'position_exists', 'position_size', 'position_pnl'
                ],
                'technical_indicators': [
                    'rsi', 'macd', 'macd_signal', 'macd_hist',
                    'cvd_trend', 'dnlf_deviation', 'dtrts_momentum', 'oryn_position'
                ],
                'market_context': [
                    'market_regime_numeric', 'volatility', 'win_rate', 'profit_factor',
                    'avg_return', 'trades_today', 'daily_target_ratio', 'regime_confidence'
                ],
                'signal_metrics': [
                    'signal_count', 'signal_agreement'
                ]
            }
            def safe_float(value, default=0):
                try:
                    return float(value) if value is not None else default
                except (ValueError, TypeError):
                    return default

            # Fill missing categories and fields with safe defaults
            for category, fields in required_features.items():
                if category not in features:
                    features[category] = {}
                for field in fields:
                    features[category].setdefault(field, 0)

            timestamp = int(datetime.now().timestamp() * 1000)
            features_json = json.dumps(features)
            self.cursor.execute(
                '''
                INSERT INTO ml_data 
                (symbol, timestamp, features, label, prediction, accuracy)
                VALUES (?, ?, ?, ?, ?, ?)
                ''',
                (symbol, timestamp, features_json, label, prediction, accuracy)
            )
            self.conn.commit()
            return True
        except Exception as e:
            self.logger.error(f"Error storing ML data: {str(e)}")
            return False
    
    
    
    def get_ml_training_data(self, symbol=None, limit=10000):
        """
        Retrieve ML training data from database with comprehensive validation

        Args:
            symbol: Trading symbol (None for all symbols)
            limit: Maximum number of records to return
        """
        try:
            if symbol:
                query = "SELECT * FROM ml_data WHERE symbol = ? ORDER BY timestamp DESC LIMIT ?"
                params = (symbol, limit)
            else:
                query = "SELECT * FROM ml_data ORDER BY timestamp DESC LIMIT ?"
                params = (limit,)

            self.cursor.execute(query, params)
            rows = self.cursor.fetchall()

            result = []
            valid_records = 0
            invalid_records = 0

            required_features = {
                'price_features': [
                    'open', 'high', 'low', 'close', 'volume',
                    'symbol_numeric', 'position_exists', 'position_size', 'position_pnl'
                ],
                'technical_indicators': [
                    'rsi', 'macd', 'macd_signal', 'macd_hist',
                    'cvd_trend', 'dnlf_deviation', 'dtrts_momentum', 'oryn_position'
                ],
                'market_context': [
                    'market_regime_numeric',
                    'volatility',
                    'win_rate',
                    'profit_factor',
                    'avg_return',
                    'trades_today',
                    'daily_target_ratio',
                    'regime_confidence'
                ],
                'signal_metrics': [
                    'signal_count',
                    'signal_agreement'
                ]
            }

            for row in rows:
                try:
                    features = json.loads(row[3])

                    # Validate feature structure
                    is_valid = True
                    missing_features = []

                    for category, required in required_features.items():
                        if not isinstance(features, dict) or category not in features:
                            is_valid = False
                            missing_features.extend([f"{category}.{f}" for f in required])
                            continue
                        for feature in required:
                            if feature not in features[category]:
                                is_valid = False
                                missing_features.append(f"{category}.{feature}")

                    # Validate numeric values
                    if is_valid:
                        try:
                            record = {
                                'id': row[0],
                                'symbol': row[1],
                                'timestamp': row[2],
                                'features': features,
                                'label': float(row[4]) if row[4] is not None else 0.0,
                                'prediction': float(row[5]) if row[5] is not None else 0.0,
                                'accuracy': float(row[6]) if row[6] is not None else 0.0
                            }
                            # Additional validation for feature values
                            all_valid = True
                            for category, feats in features.items():
                                if isinstance(feats, dict):
                                    for feature, value in feats.items():
                                        if not isinstance(value, (int, float)):
                                            all_valid = False
                                            self.logger.warning(f"Invalid value for {category}.{feature}: {value}")
                            if all_valid:
                                result.append(record)
                                valid_records += 1
                            else:
                                invalid_records += 1
                        except (ValueError, TypeError) as e:
                            invalid_records += 1
                            self.logger.warning(f"Numeric conversion error for record {row[0]}: {str(e)}")
                    else:
                        invalid_records += 1
                        self.logger.warning(f"Record {row[0]} missing required features: {', '.join(missing_features)}")

                except json.JSONDecodeError as e:
                    invalid_records += 1
                    self.logger.warning(f"JSON decode error for record {row[0]}: {str(e)}")

            self.logger.info(f"Data collection statistics:")
            self.logger.info(f"Total records processed: {len(rows)}")
            self.logger.info(f"Valid records: {valid_records}")
            self.logger.info(f"Invalid records: {invalid_records}")
            self.logger.info(f"Valid data ratio: {valid_records/len(rows)*100:.2f}%")

            if valid_records < limit * 0.5:
                self.logger.warning(f"Low valid data ratio. Check data collection pipeline.")

            return result

        except Exception as e:
            self.logger.error(f"Error retrieving ML training data: {str(e)}")
            self.logger.error(traceback.format_exc())
            raise
  
    
    def sync_with_api(self, symbols, timeframes, days_back=30):
        """
        Sync historical data with Bybit API to fill gaps
        
        Args:
            symbols: List of symbols to sync
            timeframes: List of timeframes to sync
            days_back: Number of days to look back
        """
        if not self.broker_client:
            self.logger.error("Cannot sync with API: broker client not connected")
            return False
            
        self.logger.info(f"Starting API sync for {len(symbols)} symbols, {len(timeframes)} timeframes")
        
        results = {
            'success': 0,
            'failed': 0,
            'symbols': {}
        }
        
        for symbol in symbols:
            results['symbols'][symbol] = {'timeframes': {}}
            
            for timeframe in timeframes:
                try:
                    # Get last timestamp from database
                    last_data = self.get_historical_klines(symbol, timeframe, limit=1)
                    
                    if last_data:
                        last_timestamp = last_data[0]['timestamp']
                    else:
                        # If no data, go back days_back days
                        last_timestamp = int((datetime.now() - timedelta(days=days_back)).timestamp() * 1000)
                    
                    # Get current time
                    current_time = int(datetime.now().timestamp() * 1000)
                    
                    # Fetch data from API
                    new_data = self._fetch_klines_from_api(symbol, timeframe, last_timestamp, current_time)
                    
                    if new_data:
                        # Convert to DataFrame
                        import pandas as pd
                        df = pd.DataFrame(new_data)
                        
                        # Store in database
                        self._store_klines(df, symbol, timeframe)
                        
                        results['symbols'][symbol]['timeframes'][timeframe] = {
                            'success': True,
                            'records': len(new_data)
                        }
                        results['success'] += 1
                    else:
                        results['symbols'][symbol]['timeframes'][timeframe] = {
                            'success': False,
                            'error': 'No data returned from API'
                        }
                        results['failed'] += 1
                        
                except Exception as e:
                    self.logger.error(f"Error syncing {symbol} {timeframe}: {str(e)}")
                    results['symbols'][symbol]['timeframes'][timeframe] = {
                        'success': False,
                        'error': str(e)
                    }
                    results['failed'] += 1
        
        # Update last sync time
        self.last_sync_time = {
            'timestamp': datetime.now().isoformat(),
            'symbols': symbols,
            'timeframes': timeframes
        }
        
        self.logger.info(f"API sync completed: {results['success']} successful, {results['failed']} failed")
        return results
    
    def _fetch_klines_from_api(self, symbol, timeframe, start_time, end_time):
        """Fetch kline data from Bybit API"""
        try:
            # Convert timeframe to API format if needed
            api_timeframe = timeframe
            
            # Make API request with proper parameters
            resp = self.broker_client.get_kline(
                category="linear",
                symbol=symbol,
                interval=str(api_timeframe),
                startTime=start_time,
                endTime=end_time,
                limit=1000  # Maximum allowed by API
            )
            
            # Process response
            if isinstance(resp, dict) and "result" in resp and "list" in resp["result"]:
                klines = resp["result"]["list"]
                
                # Convert to standard format
                result = []
                for kline in klines:
                    # Bybit format: [timestamp, open, high, low, close, volume, ...]
                    result.append({
                        'timestamp': int(kline[0]),
                        'open': float(kline[1]),
                        'high': float(kline[2]),
                        'low': float(kline[3]),
                        'close': float(kline[4]),
                        'volume': float(kline[5])
                    })
                
                return result
            else:
                self.logger.warning(f"Unexpected API response format: {resp}")
                return []
                
        except Exception as e:
            self.logger.error(f"Error fetching klines from API: {str(e)}")
            return []
    
    def get_data_stats(self):
        """Get statistics about stored data"""
        try:
            # Get overall database stats
            self.cursor.execute("SELECT COUNT(*) FROM klines")
            total_klines = self.cursor.fetchone()[0]
            
            self.cursor.execute("SELECT COUNT(*) FROM ticks")
            total_ticks = self.cursor.fetchone()[0]
            
            self.cursor.execute("SELECT COUNT(*) FROM ml_data")
            total_ml_records = self.cursor.fetchone()[0]
            
            # Get symbol-specific stats
            self.cursor.execute("SELECT symbol, COUNT(*) FROM klines GROUP BY symbol")
            symbol_klines = {row[0]: row[1] for row in self.cursor.fetchall()}
            
            self.cursor.execute("SELECT symbol, COUNT(*) FROM ticks GROUP BY symbol")
            symbol_ticks = {row[0]: row[1] for row in self.cursor.fetchall()}
            
            # Get timeframe stats
            self.cursor.execute("SELECT symbol, timeframe, COUNT(*) FROM klines GROUP BY symbol, timeframe")
            timeframe_stats = {}
            for row in self.cursor.fetchall():
                symbol, timeframe, count = row
                if symbol not in timeframe_stats:
                    timeframe_stats[symbol] = {}
                timeframe_stats[symbol][timeframe] = count
            
            # Calculate date ranges
            self.cursor.execute("SELECT symbol, timeframe, MIN(timestamp), MAX(timestamp) FROM klines GROUP BY symbol, timeframe")
            date_ranges = {}
            for row in self.cursor.fetchall():
                symbol, timeframe, min_ts, max_ts = row
                if symbol not in date_ranges:
                    date_ranges[symbol] = {}
                date_ranges[symbol][timeframe] = {
                    'first': datetime.fromtimestamp(min_ts/1000).isoformat() if min_ts else None,
                    'last': datetime.fromtimestamp(max_ts/1000).isoformat() if max_ts else None
                }
            
            # Combine all stats
            return {
                'total': {
                    'klines': total_klines,
                    'ticks': total_ticks,
                    'ml_records': total_ml_records
                },
                'symbols': {
                    symbol: {
                        'klines': symbol_klines.get(symbol, 0),
                        'ticks': symbol_ticks.get(symbol, 0),
                        'timeframes': timeframe_stats.get(symbol, {}),
                        'date_ranges': date_ranges.get(symbol, {})
                    } for symbol in set(list(symbol_klines.keys()) + list(symbol_ticks.keys()))
                },
                'last_sync': self.last_sync_time,
                'migration_status': self.migration_status
            }
            
        except Exception as e:
            self.logger.error(f"Error getting data stats: {str(e)}")
            return {
                'error': str(e)
            }
    
    def export_data(self, symbol, timeframe=None, start_time=None, end_time=None, format='csv'):
        """
        Export data to file
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe (None for tick data)
            start_time: Start timestamp
            end_time: End timestamp
            format: Export format ('csv' or 'json')
            
        Returns:
            Path to exported file
        """
        try:
            # Create export directory
            export_dir = os.path.join(self.data_dir, 'exports')
            os.makedirs(export_dir, exist_ok=True)
            
            # Generate filename
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            if timeframe:
                filename = f"{symbol}_{timeframe}_{timestamp}"
                data = self.get_historical_klines(symbol, timeframe, start_time, end_time, limit=100000)
            else:
                filename = f"{symbol}_ticks_{timestamp}"
                data = self.get_historical_ticks(symbol, start_time, end_time, limit=100000)
            
            # Export based on format
            if format.lower() == 'csv':
                filepath = os.path.join(export_dir, f"{filename}.csv")
                
                import pandas as pd
                df = pd.DataFrame(data)
                df.to_csv(filepath, index=False)
            else:
                filepath = os.path.join(export_dir, f"{filename}.json")
                
                with open(filepath, 'w') as f:
                    json.dump(data, f, indent=2)
            
            self.logger.info(f"Data exported to {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"Error exporting data: {str(e)}")
            return None
    
    def cleanup(self):
        """Close database connection and perform cleanup"""
        try:
            if hasattr(self, 'conn') and self.conn:
                self.conn.close()
                self.logger.info("Database connection closed")
        except Exception as e:
            self.logger.error(f"Error during cleanup: {str(e)}")



# ------------------------------------------------------------------------
# Dataclasses for clean signal & context handling
# ------------------------------------------------------------------------


@dataclass
class MacroContext:
    btc_oil_score: float = 50.0
    btc_oil_slope: float = 0.0
    btc_oil_state: str = "Neutral"

    spy_dxy_score: float = 50.0
    spy_dxy_slope: float = 0.0
    spy_dxy_state: str = "Neutral"

    spy_dxy_cross_flag: bool = False   # yellow cross / hug orange → sell / risk-off
    spy_dxy_hedge_flag: bool = False   # orange dots → early hedge

    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class MicroContext:
    symbol: str
    mid_price: float
    local_trend: float          # recent slope of price
    vol_norm: float             # normalized volatility
    of_imbalance: float         # bid/ask volume imbalance [-1,1]
    spoof_score: float          # 0–1 estimate of spoofiness
    spread_bps: float           # spread in bps


@dataclass
class CoreSignal:
    symbol: str
    direction: str            # "long" or "short"
    confidence: float         # 0–1
    regime_state: str         # Markov state label
    macro: MacroContext
    micro: MicroContext
    features: Dict[str, float]
    metadata: Dict[str, Any]


# ------------------------------------------------------------------------
# Simple 4-state Markov regime model
# ------------------------------------------------------------------------


class MarkovRegimeModel:
    """
    Tiny Markov chain with 4 states:
        0 = RISK_OFF
        1 = NEUTRAL
        2 = RISK_ON
        3 = CONTINUATION (strong trend, your ⚡ state)
    """

    STATES = ["RISK_OFF", "NEUTRAL", "RISK_ON", "CONTINUATION"]

    def __init__(self):
        self.state_idx = 1  # start NEUTRAL

    def update(self, macro: MacroContext, local_trend: float) -> str:
        """
        Update regime based on macro extremes & local trend.
        Returns the new state label.
        """
        # base self-transition probability
        stay_prob = 0.7

        # bias from macro panels
        risk_bias = 0.0
        # btc/oil high + positive slope → risk on / continuation
        if macro.btc_oil_score > 70 and macro.btc_oil_slope > 0:
            risk_bias += 0.4
        elif macro.btc_oil_score < 30 and macro.btc_oil_slope < 0:
            risk_bias -= 0.4

        # spy/dxy cross → risk-off short
        if macro.spy_dxy_cross_flag:
            risk_bias -= 0.5
        elif macro.spy_dxy_score > 65 and macro.spy_dxy_slope > 0:
            risk_bias += 0.2

        # local trend
        if local_trend > 0:
            risk_bias += 0.1
        elif local_trend < 0:
            risk_bias -= 0.1

        # convert to transition
        current = self.state_idx
        roll = random.random()

        if roll < stay_prob:
            # remain in same state but allow state-dependent drift
            if current == 2 and risk_bias > 0.5:
                self.state_idx = 3  # RISK_ON → CONTINUATION
            elif current == 1 and risk_bias < -0.5:
                self.state_idx = 0  # NEUTRAL → RISK_OFF
        else:
            # transitions driven by sign of bias
            if risk_bias > 0.25:
                if current <= 1:
                    self.state_idx = 2
                else:
                    self.state_idx = 3
            elif risk_bias < -0.25:
                if current >= 1:
                    self.state_idx = 0
                else:
                    self.state_idx = 1
            # small bias: drift towards neutral
            else:
                self.state_idx = 1

        return self.STATES[self.state_idx]

    def get_regime(self, symbol: str) -> str:
        """
        Return current regime state for compatibility with LearningEngine.
        Symbol parameter maintained for interface compatibility.
        """
        return self.STATES[self.state_idx]


# =========================
# Data containers
# =========================

@dataclass
class BookSnapshot:
    ts: float
    bids: List[Tuple[float, float]]  # [(price, size), ...] sorted desc price
    asks: List[Tuple[float, float]]  # [(price, size), ...] sorted asc price
    mid: float
    spread: float


@dataclass
class MicroFeatures:
    ts: float
    symbol: str

    # LWI / liquidity withdrawal
    depth_near: float
    depth_near_ema: float
    depth_recency_dev: float   # how recently depth was restored at similar levels
    depth_collapse: float      # (depth_near_ema - depth_near) / depth_near_ema

    # EGI / execution gradient
    limit_to_market_delta: float
    cancel_to_replace: float
    book_compression_vel: float
    flip_density: float

    # basic microstructure
    spread: float
    spread_vel: float
    order_flow_imbalance: float
    trade_rate: float

    # priors
    hour_utc: int
    regime: str = "unknown"
    player_cluster: int = -1

    # derived signals
    lwi: float = 0.0
    egi: float = 0.0


@dataclass
class TradeOutcome:
    ts_open: float
    ts_close: float
    symbol: str
    side: str
    pnl: float
    ret: float
    regime: str
    entry_features: Dict[str, float]
    exit_features: Dict[str, float]


# =========================
# Core modules
# =========================

class OrderBookMemory:
    """
    Stores rolling orderbook-derived state and computes 'liquidity memory':
      - expected depth profile by hour/regime
      - depth decay / restoration recency
      - level persistence around key prices
    """

    def __init__(self, window_secs: int = 600, depth_bps: int = 20):
        self.window_secs = window_secs
        self.depth_bps = depth_bps
        self.books: Dict[str, deque[BookSnapshot]] = defaultdict(deque)
        self.depth_ema: Dict[str, float] = defaultdict(lambda: 0.0)
        self.depth_ema_alpha = 0.05

        # "depth restoration recency" memory (symbol -> deque of (ts, depth_near))
        self.depth_restoration: Dict[str, deque[Tuple[float, float]]] = defaultdict(deque)

    def _trim(self, dq: deque, now: float):
        while dq and (now - dq[0].ts) > self.window_secs:
            dq.popleft()

    def ingest_snapshot(self, symbol: str, snap: BookSnapshot):
        dq = self.books[symbol]
        dq.append(snap)
        self._trim(dq, snap.ts)

        # compute depth_near quickly for EMA memory
        depth_near = self.depth_near_mid(symbol, snap)
        prev = self.depth_ema[symbol] if self.depth_ema[symbol] > 0 else depth_near
        self.depth_ema[symbol] = (1 - self.depth_ema_alpha) * prev + self.depth_ema_alpha * depth_near

        # update restoration memory when depth rebounds meaningfully
        if depth_near > 0 and self.depth_ema[symbol] > 0:
            if depth_near / max(1e-9, self.depth_ema[symbol]) > 0.95:
                rr = self.depth_restoration[symbol]
                rr.append((snap.ts, depth_near))
                while rr and (snap.ts - rr[0][0]) > 6 * 3600:  # keep 6h
                    rr.popleft()

    def depth_near_mid(self, symbol: str, snap: BookSnapshot) -> float:
        """
        Depth within +/- depth_bps around mid.
        """
        band = snap.mid * (self.depth_bps / 10000.0)
        lo, hi = snap.mid - band, snap.mid + band

        d = 0.0
        for p, sz in snap.bids:
            if p < lo: break
            d += sz
        for p, sz in snap.asks:
            if p > hi: break
            d += sz
        return d

    def compute_depth_recency_deviation(self, symbol: str, now: float) -> float:
        """
        'How recently was liquidity restored at similar levels?'
        Returns a 0..1 style score (higher = more abnormal / overdue).
        """
        rr = self.depth_restoration.get(symbol)
        if not rr:
            return 0.5  # neutral until learned

        # If no restoration in a while -> overdue
        last_ts = rr[-1][0]
        dt = max(0.0, now - last_ts)
        # map 0..30min => 0..1, cap
        return min(1.0, dt / (30 * 60))


class TimeOfDayPriors:
    """
    Learns distributions by hour (and optionally by regime):
      - avg LWI/EGI
      - success rates conditional on (hour, regime, cluster)
      - used to bias thresholds + sizing + "don't trade this hour" gates
    """
    def __init__(self):
        self.stats = defaultdict(lambda: {"n": 0, "lwi": 0.0, "egi": 0.0, "win": 0, "ret": 0.0})

    def update(self, hour: int, regime: str, cluster: int, lwi: float, egi: float, is_win: Optional[bool] = None, ret: Optional[float] = None):
        key = (hour, regime, cluster)
        s = self.stats[key]
        s["n"] += 1
        s["lwi"] += (lwi - s["lwi"]) / s["n"]
        s["egi"] += (egi - s["egi"]) / s["n"]
        if is_win is not None:
            s["win"] += 1 if is_win else 0
        if ret is not None:
            s["ret"] += (ret - s["ret"]) / s["n"]

    def prior_multiplier(self, hour: int, regime: str, cluster: int) -> float:
        """
        >1 => historically favorable conditions, <1 => caution
        """
        key = (hour, regime, cluster)
        s = self.stats.get(key)
        if not s or s["n"] < 30:
            return 1.0
        win_rate = (s["win"] / max(1, s["n"]))
        # simple shaping: 0.45..0.65 => 0.9..1.1
        return float(np.clip(1.0 + (win_rate - 0.55) * 1.0, 0.85, 1.15))


class PlayerBehaviorClustering:
    """
    Online-ish clustering of behavior states (no true participant IDs needed).
    Clusters on features that represent 'execution preference shifts' + withdrawal.
    """
    def __init__(self, k: int = 6, warmup: int = 200):
        self.k = k
        self.warmup = warmup
        self.buf = deque(maxlen=5000)
        self.centroids: Optional[np.ndarray] = None

    def _vec(self, f: MicroFeatures) -> np.ndarray:
        return np.array([
            f.lwi, f.egi,
            f.depth_collapse,
            f.limit_to_market_delta,
            f.cancel_to_replace,
            f.book_compression_vel,
            f.flip_density,
            f.order_flow_imbalance,
            f.trade_rate,
            f.spread,
            f.spread_vel
        ], dtype=np.float64)

    def update_and_predict(self, f: MicroFeatures) -> int:
        x = self._vec(f)
        self.buf.append(x)

        if self.centroids is None and len(self.buf) >= self.warmup:
            self.centroids = self._kmeans_init(np.array(self.buf), self.k)

        if self.centroids is None:
            return -1

        # assign
        d = np.linalg.norm(self.centroids - x[None, :], axis=1)
        c = int(np.argmin(d))

        # small online update
        lr = 0.03
        self.centroids[c] = (1 - lr) * self.centroids[c] + lr * x
        return c

    def _kmeans_init(self, X: np.ndarray, k: int) -> np.ndarray:
        # lightweight init: random subset then refine a few steps
        rng = np.random.default_rng(42)
        C = X[rng.choice(len(X), size=k, replace=False)].copy()
        for _ in range(10):
            D = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
            lab = np.argmin(D, axis=1)
            for i in range(k):
                m = X[lab == i]
                if len(m) > 0:
                    C[i] = m.mean(axis=0)
        return C


class InvestorReportingHooks:
    """
    Persisted metrics + periodic snapshots + audit trails.
    Keep it boring, consistent, and exportable.
    """
    def __init__(self, out_dir: str = "data/investor_reports"):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.equity_curve = []  # [(ts, equity)]
        self.trade_log: List[TradeOutcome] = []

    def on_equity(self, ts: float, equity: float):
        self.equity_curve.append((ts, equity))

    def on_trade_closed(self, outcome: TradeOutcome):
        self.trade_log.append(outcome)

    def export_snapshot(self, extra: Optional[Dict[str, Any]] = None):
        now = datetime.now(timezone.utc).isoformat()
        snap = {
            "timestamp": now,
            "num_trades": len(self.trade_log),
            "equity_curve_points": len(self.equity_curve),
            "summary": self._summary(),
            "extra": extra or {}
        }
        path = os.path.join(self.out_dir, f"snapshot_{int(time.time())}.json")
        with open(path, "w") as f:
            json.dump(snap, f, indent=2)

        # trade log (append-friendly)
        tpath = os.path.join(self.out_dir, "trades.jsonl")
        with open(tpath, "a") as f:
            f.write(json.dumps(asdict(self.trade_log[-1])) + "\n") if self.trade_log else None

    def _summary(self) -> Dict[str, Any]:
        if not self.trade_log:
            return {"win_rate": 0, "profit_factor": 0, "avg_return": 0, "max_dd": 0}

        pnls = np.array([t.pnl for t in self.trade_log], dtype=np.float64)
        wins = (pnls > 0).sum()
        losses = np.abs(pnls[pnls < 0]).sum()
        gains = pnls[pnls > 0].sum()
        pf = float(gains / max(1e-9, losses))

        rets = np.array([t.ret for t in self.trade_log], dtype=np.float64)
        avg_ret = float(rets.mean())

        # max drawdown on realized equity from pnl cumsum
        eq = np.cumsum(pnls)
        peak = np.maximum.accumulate(eq)
        dd = (eq - peak)
        max_dd = float(dd.min()) if len(dd) else 0.0

        return {
            "win_rate": float(wins / max(1, len(pnls))),
            "profit_factor": pf,
            "avg_return": avg_ret,
            "max_drawdown_realized": max_dd
        }


# =========================
# LearningEngine
# =========================

class LearningEngine:
    """
    Designed to plug into AutoMLTrader + Markov pipeline.

    Responsibilities:
      1) Orderbook memory -> LWI + depth recency deviation
      2) Time-of-day priors -> threshold/sizing multipliers
      3) Player behavior clustering -> cluster ID used by priors + gating
      4) Reporting hooks -> investor-grade exports
      5) Stress-test harness hooks -> chop/crash/squeeze validation
    """

    def __init__(self, logger, markov_adapter, out_dir="data/investor_reports"):
        self.logger = logger
        self.markov = markov_adapter  # must expose: get_regime(symbol) -> str

        self.obm = OrderBookMemory(window_secs=600, depth_bps=20)
        self.priors = TimeOfDayPriors()
        self.clusterer = PlayerBehaviorClustering(k=6, warmup=300)
        self.report = InvestorReportingHooks(out_dir=out_dir)

        # rolling micro features
        self.last_features: Dict[str, MicroFeatures] = {}
        self.micro_hist: Dict[str, deque[MicroFeatures]] = defaultdict(lambda: deque(maxlen=2000))

        # execution-flow counters (these must be fed by your exchange adapter)
        self._flow: Dict[str, Dict[str, float]] = defaultdict(lambda: {
            "limit_count": 0, "market_count": 0,
            "cancel_count": 0, "replace_count": 0,
            "flip_count": 0,
            "trade_count": 0,
            "last_spread": 0.0,
            "last_mid": 0.0,
            "last_ts": 0.0,
        })

    # ---------- FEED INTEGRATION ----------

    def on_orderbook(self, symbol: str, ts: float, bids: List[Tuple[float, float]], asks: List[Tuple[float, float]]):
        if not bids or not asks:
            return
        mid = (bids[0][0] + asks[0][0]) / 2.0
        spread = max(0.0, asks[0][0] - bids[0][0])

        snap = BookSnapshot(ts=ts, bids=bids, asks=asks, mid=mid, spread=spread)
        self.obm.ingest_snapshot(symbol, snap)

        # update spread velocity state
        flow = self._flow[symbol]
        last_spread = flow["last_spread"]
        flow["last_spread"] = spread
        flow["last_mid"] = mid
        flow["last_ts"] = ts

        # compute/update micro-features (cheap version)
        f = self._compute_microfeatures(symbol, ts, spread, last_spread)
        self.last_features[symbol] = f
        self.micro_hist[symbol].append(f)

    def on_order_event(self, symbol: str, ts: float, event_type: str):
        """
        Feed these from your exchange adapter:
          event_type in {"limit_new","market_new","cancel","replace","flip_side","trade"}
        """
        flow = self._flow[symbol]
        if event_type == "limit_new":
            flow["limit_count"] += 1
        elif event_type == "market_new":
            flow["market_count"] += 1
        elif event_type == "cancel":
            flow["cancel_count"] += 1
        elif event_type == "replace":
            flow["replace_count"] += 1
        elif event_type == "flip_side":
            flow["flip_count"] += 1
        elif event_type == "trade":
            flow["trade_count"] += 1

    # ---------- OUTPUTS USED BY YOUR PIPELINE ----------

    def enrich_signal(self, symbol: str, signal: Dict[str, Any]) -> Dict[str, Any]:
        """
        Called inside your AutoMLTrader flow before verify_signal_quality / sizing / execution.
        Adds LWI/EGI/time priors/player cluster/regime and gives a compact gating suggestion.
        """
        f = self.last_features.get(symbol)
        if not f:
            signal["learning"] = {"ready": False}
            return signal

        regime = self.markov.get_regime(symbol) if self.markov else "unknown"
        f.regime = regime

        # cluster
        c = self.clusterer.update_and_predict(f)
        f.player_cluster = c

        # update priors without outcome (feature-only)
        self.priors.update(f.hour_utc, regime, c, f.lwi, f.egi)

        # time prior multiplier
        m = self.priors.prior_multiplier(f.hour_utc, regime, c)

        # core “don’t enter / hedge” logic from your screenshots:
        # depth collapses (LWI high) while urgency rises (EGI high) => hedge/stand down unless already in.
        stand_down = (f.lwi > 0.75 and f.egi > 0.70)

        signal["learning"] = {
            "ready": True,
            "regime": regime,
            "hour_utc": f.hour_utc,
            "player_cluster": c,
            "lwi": float(f.lwi),
            "egi": float(f.egi),
            "depth_recency_dev": float(f.depth_recency_dev),
            "prior_mult": float(m),
            "stand_down": bool(stand_down),
            "notes": "LWI↑ + EGI↑ = participant absence + urgency clustering"
        }
        return signal

    def threshold_multiplier(self, symbol: str) -> float:
        """
        Feed this into your dynamic quality threshold:
          final_threshold = base_threshold * learning.threshold_multiplier(...)
        """
        f = self.last_features.get(symbol)
        if not f:
            return 1.0
        regime = self.markov.get_regime(symbol) if self.markov else "unknown"
        c = f.player_cluster
        m = self.priors.prior_multiplier(f.hour_utc, regime, c)

        # if liquidity withdrawal is extreme, raise bar for entries
        if f.lwi > 0.80:
            return 1.05 / m
        return 1.00 / m

    # ---------- TRADE OUTCOME LEARNING ----------

    def on_trade_closed(self, outcome: TradeOutcome):
        """
        Call this when a position is closed. This is where priors become real.
        """
        is_win = outcome.pnl > 0
        hour = datetime.fromtimestamp(outcome.ts_open, tz=timezone.utc).hour
        key_regime = outcome.regime
        cluster = int(outcome.entry_features.get("player_cluster", -1))
        lwi = float(outcome.entry_features.get("lwi", 0.0))
        egi = float(outcome.entry_features.get("egi", 0.0))

        self.priors.update(hour, key_regime, cluster, lwi, egi, is_win=is_win, ret=outcome.ret)
        self.report.on_trade_closed(outcome)

    # ---------- INTERNAL FEATURE BUILDERS ----------

    def _compute_microfeatures(self, symbol: str, ts: float, spread: float, last_spread: float) -> MicroFeatures:
        hour = datetime.fromtimestamp(ts, tz=timezone.utc).hour

        # orderbook memory features
        dq = self.obm.books.get(symbol)
        if not dq:
            depth_near = 0.0
        else:
            depth_near = self.obm.depth_near_mid(symbol, dq[-1])

        depth_ema = self.obm.depth_ema[symbol] if self.obm.depth_ema[symbol] > 0 else depth_near
        depth_collapse = float(np.clip((depth_ema - depth_near) / max(1e-9, depth_ema), 0.0, 1.5))
        depth_recency_dev = self.obm.compute_depth_recency_deviation(symbol, ts)

        # flow features (must be fed from adapter)
        flow = self._flow[symbol]
        lm = (flow["market_count"] + 1e-9)
        ll = (flow["limit_count"] + 1e-9)
        limit_to_market = ll / lm

        # use delta vs recent baseline (cheap: compare to 1.0)
        limit_to_market_delta = float(np.clip((limit_to_market - 1.0), -3.0, 3.0))

        canc = flow["cancel_count"] + 1e-9
        repl = flow["replace_count"] + 1e-9
        cancel_to_replace = float(np.clip(canc / repl, 0.0, 10.0))

        # book compression velocity: spread tightening + depth shrinking indicates “compression”
        spread_vel = float(np.clip(spread - last_spread, -1.0, 1.0))
        book_compression_vel = float(np.clip((-spread_vel) + depth_collapse, 0.0, 2.0))

        # flip density scaled by time
        dt = max(1e-3, ts - max(0.0, flow["last_ts"]))
        flip_density = float(np.clip((flow["flip_count"] / dt), 0.0, 50.0))

        # trade rate
        trade_rate = float(np.clip((flow["trade_count"] / dt), 0.0, 500.0))

        # placeholder OFI (replace with your L2/L3 OFI)
        order_flow_imb = 0.0

        f = MicroFeatures(
            ts=ts, symbol=symbol,
            depth_near=depth_near,
            depth_near_ema=depth_ema,
            depth_recency_dev=depth_recency_dev,
            depth_collapse=depth_collapse,
            limit_to_market_delta=limit_to_market_delta,
            cancel_to_replace=cancel_to_replace,
            book_compression_vel=book_compression_vel,
            flip_density=flip_density,
            spread=spread,
            spread_vel=spread_vel,
            order_flow_imbalance=order_flow_imb,
            trade_rate=trade_rate,
            hour_utc=hour,
        )

        # Build LWI / EGI (0..1-ish) from your screenshots
        f.lwi = float(np.clip(
            0.45 * depth_collapse +
            0.25 * depth_recency_dev +
            0.15 * np.clip(spread / max(1e-9, (flow["last_mid"] * 1e-4 + 1e-9)), 0.0, 1.0) +
            0.15 * np.clip(book_compression_vel / 2.0, 0.0, 1.0),
            0.0, 1.0
        ))

        f.egi = float(np.clip(
            0.35 * np.clip(-limit_to_market_delta / 3.0, 0.0, 1.0) +  # shift passive->aggressive
            0.25 * np.clip(cancel_to_replace / 5.0, 0.0, 1.0) +
            0.20 * np.clip(book_compression_vel / 2.0, 0.0, 1.0) +
            0.20 * np.clip(flip_density / 20.0, 0.0, 1.0),
            0.0, 1.0
        ))

        return f


# =========================
# Stress testing harness
# =========================

class StressTester:
    """
    Offline harness: feed recorded micro data + trades into LearningEngine
    and evaluate outcomes across chop/crash/squeeze regimes.
    """
    def __init__(self, logger):
        self.logger = logger

    def classify_regime(self, returns: np.ndarray, vol: np.ndarray) -> str:
        # simple placeholders; swap for your Markov / regime detector
        v = float(np.nanmean(vol))
        r = float(np.nanmean(returns))
        if v > np.nanpercentile(vol, 85) and r < 0:
            return "crash"
        if v > np.nanpercentile(vol, 85) and r > 0:
            return "squeeze"
        return "chop"

    def run(self, engine: LearningEngine, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        dataset item expected to include:
          - orderbook snapshots/events
          - close outcomes
          - pre-labeled regime or enough data to label
        """
        by_regime = defaultdict(lambda: {"n": 0, "stand_down_hits": 0, "pnl": 0.0})
        for row in dataset:
            regime = row.get("regime", "unknown")

            if row["type"] == "book":
                engine.on_orderbook(row["symbol"], row["ts"], row["bids"], row["asks"])
            elif row["type"] == "event":
                engine.on_order_event(row["symbol"], row["ts"], row["event_type"])
            elif row["type"] == "signal":
                sig = engine.enrich_signal(row["symbol"], dict(row["signal"]))
                sd = sig.get("learning", {}).get("stand_down", False)
                by_regime[regime]["stand_down_hits"] += 1 if sd else 0
            elif row["type"] == "close":
                engine.on_trade_closed(row["outcome"])
                by_regime[regime]["n"] += 1
                by_regime[regime]["pnl"] += float(row["outcome"].pnl)

        return {"by_regime": by_regime}


class TimeOfDayPriors:
    """
    Learns distributions by hour (and optionally by regime):
      - avg LWI/EGI
      - success rates conditional on (hour, regime, cluster)
      - used to bias thresholds + sizing + "don't trade this hour" gates
    """
    def __init__(self):
        self.stats = defaultdict(lambda: {"n": 0, "lwi": 0.0, "egi": 0.0, "win": 0, "ret": 0.0})

    def update(self, hour: int, regime: str, cluster: int, lwi: float, egi: float, is_win: Optional[bool] = None, ret: Optional[float] = None):
        key = (hour, regime, cluster)
        s = self.stats[key]
        s["n"] += 1
        s["lwi"] += (lwi - s["lwi"]) / s["n"]
        s["egi"] += (egi - s["egi"]) / s["n"]
        if is_win is not None:
            s["win"] += 1 if is_win else 0
        if ret is not None:
            s["ret"] += (ret - s["ret"]) / s["n"]

    def prior_multiplier(self, hour: int, regime: str, cluster: int) -> float:
        """
        >1 => historically favorable conditions, <1 => caution
        """
        key = (hour, regime, cluster)
        s = self.stats.get(key)
        if not s or s["n"] < 30:
            return 1.0
        win_rate = (s["win"] / max(1, s["n"]))
        # simple shaping: 0.45..0.65 => 0.9..1.1
        return float(np.clip(1.0 + (win_rate - 0.55) * 1.0, 0.85, 1.15))


class PlayerBehaviorClustering:
    """
    Online-ish clustering of behavior states (no true participant IDs needed).
    Clusters on features that represent 'execution preference shifts' + withdrawal.
    """
    def __init__(self, k: int = 6, warmup: int = 200):
        self.k = k
        self.warmup = warmup
        self.buf = deque(maxlen=5000)
        self.centroids: Optional[np.ndarray] = None

    def _vec(self, f: MicroFeatures) -> np.ndarray:
        return np.array([
            f.lwi, f.egi,
            f.depth_collapse,
            f.limit_to_market_delta,
            f.cancel_to_replace,
            f.book_compression_vel,
            f.flip_density,
            f.order_flow_imbalance,
            f.trade_rate,
            f.spread,
            f.spread_vel
        ], dtype=np.float64)

    def update_and_predict(self, f: MicroFeatures) -> int:
        x = self._vec(f)
        self.buf.append(x)

        if self.centroids is None and len(self.buf) >= self.warmup:
            self.centroids = self._kmeans_init(np.array(self.buf), self.k)

        if self.centroids is None:
            return -1

        # assign
        d = np.linalg.norm(self.centroids - x[None, :], axis=1)
        c = int(np.argmin(d))

        # small online update
        lr = 0.03
        self.centroids[c] = (1 - lr) * self.centroids[c] + lr * x
        return c

    def _kmeans_init(self, X: np.ndarray, k: int) -> np.ndarray:
        # lightweight init: random subset then refine a few steps
        rng = np.random.default_rng(42)
        C = X[rng.choice(len(X), size=k, replace=False)].copy()
        for _ in range(10):
            D = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
            lab = np.argmin(D, axis=1)
            for i in range(k):
                m = X[lab == i]
                if len(m) > 0:
                    C[i] = m.mean(axis=0)
        return C


class InvestorReportingHooks:
    """
    Persisted metrics + periodic snapshots + audit trails.
    Keep it boring, consistent, and exportable.
    """
    def __init__(self, out_dir: str = "data/investor_reports"):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.equity_curve = []  # [(ts, equity)]
        self.trade_log: List[TradeOutcome] = []

    def on_equity(self, ts: float, equity: float):
        self.equity_curve.append((ts, equity))

    def on_trade_closed(self, outcome: TradeOutcome):
        self.trade_log.append(outcome)

    def export_snapshot(self, extra: Optional[Dict[str, Any]] = None):
        now = datetime.now(timezone.utc).isoformat()
        snap = {
            "timestamp": now,
            "num_trades": len(self.trade_log),
            "equity_curve_points": len(self.equity_curve),
            "summary": self._summary(),
            "extra": extra or {}
        }
        path = os.path.join(self.out_dir, f"snapshot_{int(time.time())}.json")
        with open(path, "w") as f:
            json.dump(snap, f, indent=2)

        # trade log (append-friendly)
        tpath = os.path.join(self.out_dir, "trades.jsonl")
        with open(tpath, "a") as f:
            f.write(json.dumps(asdict(self.trade_log[-1])) + "\n") if self.trade_log else None

    def _summary(self) -> Dict[str, Any]:
        if not self.trade_log:
            return {"win_rate": 0, "profit_factor": 0, "avg_return": 0, "max_dd": 0}

        pnls = np.array([t.pnl for t in self.trade_log], dtype=np.float64)
        wins = (pnls > 0).sum()
        losses = np.abs(pnls[pnls < 0]).sum()
        gains = pnls[pnls > 0].sum()
        pf = float(gains / max(1e-9, losses))

        rets = np.array([t.ret for t in self.trade_log], dtype=np.float64)
        avg_ret = float(rets.mean())

        # max drawdown on realized equity from pnl cumsum
        eq = np.cumsum(pnls)
        peak = np.maximum.accumulate(eq)
        dd = (eq - peak)
        max_dd = float(dd.min()) if len(dd) else 0.0

        return {
            "win_rate": float(wins / max(1, len(pnls))),
            "profit_factor": pf,
            "avg_return": avg_ret,
            "max_drawdown_realized": max_dd
        }


# =========================
# LearningEngine
# =========================

class LearningEngine:
    """
    Designed to plug into AutoMLTrader + Markov pipeline.

    Responsibilities:
      1) Orderbook memory -> LWI + depth recency deviation
      2) Time-of-day priors -> threshold/sizing multipliers
      3) Player behavior clustering -> cluster ID used by priors + gating
      4) Reporting hooks -> investor-grade exports
      5) Stress-test harness hooks -> chop/crash/squeeze validation
    """

    def __init__(self, logger, markov_adapter, out_dir="data/investor_reports"):
        self.logger = logger
        self.markov = markov_adapter  # must expose: get_regime(symbol) -> str

        self.obm = OrderBookMemory(window_secs=600, depth_bps=20)
        self.priors = TimeOfDayPriors()
        self.clusterer = PlayerBehaviorClustering(k=6, warmup=300)
        self.report = InvestorReportingHooks(out_dir=out_dir)

        # rolling micro features
        self.last_features: Dict[str, MicroFeatures] = {}
        self.micro_hist: Dict[str, deque[MicroFeatures]] = defaultdict(lambda: deque(maxlen=2000))

        # execution-flow counters (these must be fed by your exchange adapter)
        self._flow: Dict[str, Dict[str, float]] = defaultdict(lambda: {
            "limit_count": 0, "market_count": 0,
            "cancel_count": 0, "replace_count": 0,
            "flip_count": 0,
            "trade_count": 0,
            "last_spread": 0.0,
            "last_mid": 0.0,
            "last_ts": 0.0,
        })

    # ---------- FEED INTEGRATION ----------

    def on_orderbook(self, symbol: str, ts: float, bids: List[Tuple[float, float]], asks: List[Tuple[float, float]]):
        if not bids or not asks:
            return
        mid = (bids[0][0] + asks[0][0]) / 2.0
        spread = max(0.0, asks[0][0] - bids[0][0])

        snap = BookSnapshot(ts=ts, bids=bids, asks=asks, mid=mid, spread=spread)
        self.obm.ingest_snapshot(symbol, snap)

        # update spread velocity state
        flow = self._flow[symbol]
        last_spread = flow["last_spread"]
        flow["last_spread"] = spread
        flow["last_mid"] = mid
        flow["last_ts"] = ts

        # compute/update micro-features (cheap version)
        f = self._compute_microfeatures(symbol, ts, spread, last_spread)
        self.last_features[symbol] = f
        self.micro_hist[symbol].append(f)

    def on_order_event(self, symbol: str, ts: float, event_type: str):
        """
        Feed these from your exchange adapter:
          event_type in {"limit_new","market_new","cancel","replace","flip_side","trade"}
        """
        flow = self._flow[symbol]
        if event_type == "limit_new":
            flow["limit_count"] += 1
        elif event_type == "market_new":
            flow["market_count"] += 1
        elif event_type == "cancel":
            flow["cancel_count"] += 1
        elif event_type == "replace":
            flow["replace_count"] += 1
        elif event_type == "flip_side":
            flow["flip_count"] += 1
        elif event_type == "trade":
            flow["trade_count"] += 1

    # ---------- OUTPUTS USED BY YOUR PIPELINE ----------

    def enrich_signal(self, symbol: str, signal: Dict[str, Any]) -> Dict[str, Any]:
        """
        Called inside your AutoMLTrader flow before verify_signal_quality / sizing / execution.
        Adds LWI/EGI/time priors/player cluster/regime and gives a compact gating suggestion.
        """
        f = self.last_features.get(symbol)
        if not f:
            signal["learning"] = {"ready": False}
            return signal

        regime = self.markov.get_regime(symbol) if self.markov else "unknown"
        f.regime = regime

        # cluster
        c = self.clusterer.update_and_predict(f)
        f.player_cluster = c

        # update priors without outcome (feature-only)
        self.priors.update(f.hour_utc, regime, c, f.lwi, f.egi)

        # time prior multiplier
        m = self.priors.prior_multiplier(f.hour_utc, regime, c)

        # core “don’t enter / hedge” logic from your screenshots:
        # depth collapses (LWI high) while urgency rises (EGI high) => hedge/stand down unless already in.
        stand_down = (f.lwi > 0.75 and f.egi > 0.70)

        signal["learning"] = {
            "ready": True,
            "regime": regime,
            "hour_utc": f.hour_utc,
            "player_cluster": c,
            "lwi": float(f.lwi),
            "egi": float(f.egi),
            "depth_recency_dev": float(f.depth_recency_dev),
            "prior_mult": float(m),
            "stand_down": bool(stand_down),
            "notes": "LWI↑ + EGI↑ = participant absence + urgency clustering"
        }
        return signal

    def threshold_multiplier(self, symbol: str) -> float:
        """
        Feed this into your dynamic quality threshold:
          final_threshold = base_threshold * learning.threshold_multiplier(...)
        """
        f = self.last_features.get(symbol)
        if not f:
            return 1.0
        regime = self.markov.get_regime(symbol) if self.markov else "unknown"
        c = f.player_cluster
        m = self.priors.prior_multiplier(f.hour_utc, regime, c)

        # if liquidity withdrawal is extreme, raise bar for entries
        if f.lwi > 0.80:
            return 1.05 / m
        return 1.00 / m

    # ---------- TRADE OUTCOME LEARNING ----------

    def on_trade_closed(self, outcome: TradeOutcome):
        """
        Call this when a position is closed. This is where priors become real.
        """
        is_win = outcome.pnl > 0
        hour = datetime.fromtimestamp(outcome.ts_open, tz=timezone.utc).hour
        key_regime = outcome.regime
        cluster = int(outcome.entry_features.get("player_cluster", -1))
        lwi = float(outcome.entry_features.get("lwi", 0.0))
        egi = float(outcome.entry_features.get("egi", 0.0))

        self.priors.update(hour, key_regime, cluster, lwi, egi, is_win=is_win, ret=outcome.ret)
        self.report.on_trade_closed(outcome)

    # ---------- INTERNAL FEATURE BUILDERS ----------

    def _compute_microfeatures(self, symbol: str, ts: float, spread: float, last_spread: float) -> MicroFeatures:
        hour = datetime.fromtimestamp(ts, tz=timezone.utc).hour

        # orderbook memory features
        dq = self.obm.books.get(symbol)
        if not dq:
            depth_near = 0.0
        else:
            depth_near = self.obm.depth_near_mid(symbol, dq[-1])

        depth_ema = self.obm.depth_ema[symbol] if self.obm.depth_ema[symbol] > 0 else depth_near
        depth_collapse = float(np.clip((depth_ema - depth_near) / max(1e-9, depth_ema), 0.0, 1.5))
        depth_recency_dev = self.obm.compute_depth_recency_deviation(symbol, ts)

        # flow features (must be fed from adapter)
        flow = self._flow[symbol]
        lm = (flow["market_count"] + 1e-9)
        ll = (flow["limit_count"] + 1e-9)
        limit_to_market = ll / lm

        # use delta vs recent baseline (cheap: compare to 1.0)
        limit_to_market_delta = float(np.clip((limit_to_market - 1.0), -3.0, 3.0))

        canc = flow["cancel_count"] + 1e-9
        repl = flow["replace_count"] + 1e-9
        cancel_to_replace = float(np.clip(canc / repl, 0.0, 10.0))

        # book compression velocity: spread tightening + depth shrinking indicates “compression”
        spread_vel = float(np.clip(spread - last_spread, -1.0, 1.0))
        book_compression_vel = float(np.clip((-spread_vel) + depth_collapse, 0.0, 2.0))

        # flip density scaled by time
        dt = max(1e-3, ts - max(0.0, flow["last_ts"]))
        flip_density = float(np.clip((flow["flip_count"] / dt), 0.0, 50.0))

        # trade rate
        trade_rate = float(np.clip((flow["trade_count"] / dt), 0.0, 500.0))

        # placeholder OFI (replace with your L2/L3 OFI)
        order_flow_imb = 0.0

        f = MicroFeatures(
            ts=ts, symbol=symbol,
            depth_near=depth_near,
            depth_near_ema=depth_ema,
            depth_recency_dev=depth_recency_dev,
            depth_collapse=depth_collapse,
            limit_to_market_delta=limit_to_market_delta,
            cancel_to_replace=cancel_to_replace,
            book_compression_vel=book_compression_vel,
            flip_density=flip_density,
            spread=spread,
            spread_vel=spread_vel,
            order_flow_imbalance=order_flow_imb,
            trade_rate=trade_rate,
            hour_utc=hour,
        )

        # Build LWI / EGI (0..1-ish) from your screenshots
        f.lwi = float(np.clip(
            0.45 * depth_collapse +
            0.25 * depth_recency_dev +
            0.15 * np.clip(spread / max(1e-9, (flow["last_mid"] * 1e-4 + 1e-9)), 0.0, 1.0) +
            0.15 * np.clip(book_compression_vel / 2.0, 0.0, 1.0),
            0.0, 1.0
        ))

        f.egi = float(np.clip(
            0.35 * np.clip(-limit_to_market_delta / 3.0, 0.0, 1.0) +  # shift passive->aggressive
            0.25 * np.clip(cancel_to_replace / 5.0, 0.0, 1.0) +
            0.20 * np.clip(book_compression_vel / 2.0, 0.0, 1.0) +
            0.20 * np.clip(flip_density / 20.0, 0.0, 1.0),
            0.0, 1.0
        ))

        return f


# =========================
# Stress testing harness
# =========================

class StressTester:
    """
    Offline harness: feed recorded micro data + trades into LearningEngine
    and evaluate outcomes across chop/crash/squeeze regimes.
    """
    def __init__(self, logger):
        self.logger = logger

    def classify_regime(self, returns: np.ndarray, vol: np.ndarray) -> str:
        # simple placeholders; swap for your Markov / regime detector
        v = float(np.nanmean(vol))
        r = float(np.nanmean(returns))
        if v > np.nanpercentile(vol, 85) and r < 0:
            return "crash"
        if v > np.nanpercentile(vol, 85) and r > 0:
            return "squeeze"
        return "chop"

    def run(self, engine: LearningEngine, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        dataset item expected to include:
          - orderbook snapshots/events
          - close outcomes
          - pre-labeled regime or enough data to label
        """
        by_regime = defaultdict(lambda: {"n": 0, "stand_down_hits": 0, "pnl": 0.0})
        for row in dataset:
            regime = row.get("regime", "unknown")

            if row["type"] == "book":
                engine.on_orderbook(row["symbol"], row["ts"], row["bids"], row["asks"])
            elif row["type"] == "event":
                engine.on_order_event(row["symbol"], row["ts"], row["event_type"])
            elif row["type"] == "signal":
                sig = engine.enrich_signal(row["symbol"], dict(row["signal"]))
                sd = sig.get("learning", {}).get("stand_down", False)
                by_regime[regime]["stand_down_hits"] += 1 if sd else 0
            elif row["type"] == "close":
                engine.on_trade_closed(row["outcome"])
                by_regime[regime]["n"] += 1
                by_regime[regime]["pnl"] += float(row["outcome"].pnl)

        return {"by_regime": by_regime}


# ------------------------------------------------------------------------
# Main trading class
# ------------------------------------------------------------------------


class AutoMLHyperliquidTrader:
    """
    Hyperliquid HFT-ish trader wired to:
      - BTC/Oil + SPY/DXY macro panels
      - Markov regime model
      - Microstructure / spoofing features from order book
      - Hooks for DecisionTree + RNN models
      - Dynamic leverage & BE-style risk management

    You plug in:
      - `HyperliquidClient` as `client`
      - Optional ML models (DT / RNN) exposing `.predict_proba(X)` style APIs.
    """
    
    # === CONFIGURABLE CONSTANTS ===
    BE_TRIGGER = 0.004        # 0.4% movement to arm breakeven
    TP_TRIGGER = 0.015        # 1.5% raw move for partial TP
    SL_TRIGGER = -0.006       # -0.6% stop loss
    BASE_RISK_FRACTION = 0.0075  # 0.75% base risk per trade
    MAX_RISK_FRACTION = 0.03     # 3% max risk
    MIN_RISK_FRACTION = 0.001    # 0.1% min risk
    MAX_LEVERAGE = 20
    MIN_LEVERAGE = 2

    def __init__(
        self,
        client,
        symbols: Optional[List[str]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.client = client
        self.logger = logger or logging.getLogger("AutoMLHyperliquidTrader")

        self.symbols = symbols or [
            "BTCUSDT",
            "ETHUSDT",
            "SOLUSDT",
            "SUIUSDT",
            "BNBUSDT",
            "XRPUSDT",
        ]

        # --- core state ---
        self._running = False
        self.markov = MarkovRegimeModel()
        self.macro_ctx: MacroContext = MacroContext()
        self.last_macro_update: float = 0.0
        self.macro_update_interval = 60.0  # seconds

        # micro / order book history
        self.orderbook_history: Dict[str, deque] = {
            s: deque(maxlen=120) for s in self.symbols
        }

        # scenario stats & player profiles
        self.scenario_stats = defaultdict(
            lambda: {"trades": 0, "wins": 0, "pnl_sum": 0.0}
        )
        self.player_profiles: Dict[str, Dict[str, Any]] = {}

        # daily performance
        self.trades_today = 0
        self.pnl_today = 0.0
        self.win_rate = 0.0
        self.profit_factor = 1.0
        self.avg_trade_return = 0.0
        self.fee_bps = 2.0  # taker ~0.02% per side (adjust as needed)

        # ML models (plug your own)
        self.dt_model = None  # DecisionTree / RandomForest style
        self.rnn_model = None  # RNN/CNN sequence model

        # scenario memory for gating
        self.win_rate_history = []
        self.profit_factor_history = []
        self.avg_return_history = []

        # mark when day started
        self.day_start = datetime.now(timezone.utc).date()

        # drawdown tracker
        self.equity_start_of_day = None
        self.max_intraday_drawdown = 0.0
        
        # Missing attributes
        self._be_state = {}
        self.gross_profit = 0.0
        self.gross_loss = 0.0
        self._wins_today = 0
        
        # Initialize LearningEngine
        self.learning_engine = LearningEngine(
            logger=self.logger,
            markov_adapter=self.markov,
            out_dir="data/investor_reports"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self):
        if self._running:
            self.logger.warning("Trader already running.")
            return
        self._running = True
        self.logger.info("Starting AutoMLHyperliquidTrader main loop...")
        self._run_loop()

    def stop(self):
        self.logger.info("Stopping trader...")
        self._running = False

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _run_loop(self):
        """
        Main synchronous loop. If you want it in a thread, wrap `start()` outside.
        """
        loop_count = 0

        while self._running:
            loop_start = time.time()
            now = datetime.now(timezone.utc)

            # daily reset
            if now.date() != self.day_start:
                self._reset_daily_state(now)

            # update macro context occasionally
            if loop_start - self.last_macro_update >= self.macro_update_interval:
                self.macro_ctx = self._compute_macro_context()
                self.last_macro_update = loop_start

            # update equity & dd guard
            self._update_equity_drawdown()

            # for each symbol: build micro, generate signal, maybe execute
            for symbol in self.symbols:
                try:
                    micro = self._compute_micro_context(symbol)
                    if micro is None:
                        continue

                    # regime update
                    regime_state = self.markov.update(self.macro_ctx, micro.local_trend)

                    # build / score signal
                    signal = self._create_core_signal(symbol, micro, regime_state)
                    if signal is None:
                        continue

                    # gating & execution
                    self._maybe_execute_signal(signal)
                    # Note: trades_today is incremented in _record_trade_result() on exit only

                except Exception as e:
                    self.logger.error(f"[{symbol}] error in loop: {e}", exc_info=True)

            # manage open positions
            try:
                self._manage_open_positions()
            except Exception as e:
                self.logger.error(f"Error in position management: {e}", exc_info=True)

            loop_count += 1
            # occasional performance log
            if loop_count % 200 == 0:
                self._log_performance_summary()

            # pacing – this is your main cadence (can tighten later)
            elapsed = time.time() - loop_start
            sleep_s = max(0.1, 0.4 - elapsed)  # target ~2.5 Hz
            time.sleep(sleep_s)

    # ------------------------------------------------------------------
    # Macro panels: BTC/Oil & SPY/DXY
    # ------------------------------------------------------------------

    def _compute_macro_context(self) -> MacroContext:
        """
        Approximate your TradingView panels. If we don't have external data
        for Oil / SPY / DXY yet, we fall back to neutral.
        """
        try:
            # ---- BTC vs Oil stress panel ----
            btc_score, btc_slope, btc_state = self._compute_btc_oil_panel()

            # ---- SPY / DXY risk panel ----
            spy_score, spy_slope, spy_state, cross_flag, hedge_flag = (
                self._compute_spy_dxy_panel()
            )

            ctx = MacroContext(
                btc_oil_score=btc_score,
                btc_oil_slope=btc_slope,
                btc_oil_state=btc_state,
                spy_dxy_score=spy_score,
                spy_dxy_slope=spy_slope,
                spy_dxy_state=spy_state,
                spy_dxy_cross_flag=cross_flag,
                spy_dxy_hedge_flag=hedge_flag,
                timestamp=datetime.now(timezone.utc),
            )
            self.logger.info(
                f"[MACRO] BTC/Oil score={ctx.btc_oil_score:.1f} "
                f"slope={ctx.btc_oil_slope:.2f} state={ctx.btc_oil_state} | "
                f"SPY/DXY score={ctx.spy_dxy_score:.1f} slope={ctx.spy_dxy_slope:.2f} "
                f"state={ctx.spy_dxy_state} cross={ctx.spy_dxy_cross_flag}"
            )
            return ctx
        except Exception as e:
            self.logger.error(f"Error computing macro context: {e}", exc_info=True)
            return MacroContext()

    def _compute_btc_oil_panel(self) -> Tuple[float, float, str]:
        """
        Compute BTC vs Oil stress score/slope/state.
        For now we approximate using only BTC if oil feed is missing.

        Returns:
            (score 0-100, slope, state_str)
        """
        try:
            # Placeholder: use BTCUSDT 1h candles as proxy
            bars = self.client.get_ohlcv("BTCUSDT", "1h", limit=100)
            if not bars:
                return 50.0, 0.0, "Neutral"

            closes = np.array([b[4] for b in bars], dtype=float)
            rets = np.diff(np.log(closes))
            vol = np.std(rets[-24:]) if len(rets) >= 24 else np.std(rets)
            vol = float(vol)

            # stress score as scaled volatility vs recent
            recent_vol = np.std(rets[-48:]) if len(rets) >= 48 else vol
            ratio = vol / (recent_vol + 1e-9)
            score = max(0.0, min(100.0, 50.0 + 30.0 * (ratio - 1.0)))

            # simple slope (trend) from last N closes
            N = min(24, len(closes) - 1)
            x = np.arange(N)
            y = closes[-N:]
            coef = np.polyfit(x, y, 1)
            slope = float(coef[0]) / y[-1]  # normalize

            # states
            if score > 80 and slope > 0:
                state = "Continuation ⚡"
            elif score > 70:
                state = "Supportive"
            elif score < 30 and slope < 0:
                state = "Exhaustion / Risk-Off"
            else:
                state = "Neutral"
            return score, slope, state
        except Exception as e:
            self.logger.error(f"BTC/Oil panel error: {e}", exc_info=True)
            return 50.0, 0.0, "Neutral"

    def _compute_spy_dxy_panel(self) -> Tuple[float, float, str, bool, bool]:
        """
        Approximate SPY vs DXY behaviour.

        In practice you should fetch SPY & DXY from a separate data source.
        Here we simulate it using BTC to keep the pipeline live.
        """
        try:
            # Placeholder: use BTC 4h as 'SPY', BTC 1h as 'DXY inverse'
            spy_bars = self.client.get_ohlcv("BTCUSDT", "4h", limit=120)
            dxy_bars = self.client.get_ohlcv("BTCUSDT", "1h", limit=240)
            if not spy_bars or not dxy_bars:
                return 50.0, 0.0, "Neutral", False, False

            spy = np.array([b[4] for b in spy_bars], dtype=float)
            dxy = np.array([b[4] for b in dxy_bars], dtype=float)

            spy_ret = np.diff(np.log(spy))[-48:]
            dxy_ret = np.diff(np.log(dxy))[-48:]

            # risk-on when SPY↑ and DXY↓
            risk_signal = spy_ret.mean() - dxy_ret.mean()
            score = max(0.0, min(100.0, 50.0 + 500.0 * risk_signal))
            slope = risk_signal

            # emulate your orange/yellow behaviour
            # cross_flag when score very high but slope turning down
            cross_flag = score > 80 and slope < 0
            hedge_flag = 70 < score <= 85 and slope < 0

            if score > 70 and slope > 0:
                state = "Risk-On / Continuation"
            elif score < 30 and slope < 0:
                state = "Risk-Off"
            else:
                state = "Neutral"

            return score, slope, state, cross_flag, hedge_flag
        except Exception as e:
            self.logger.error(f"SPY/DXY panel error: {e}", exc_info=True)
            return 50.0, 0.0, "Neutral", False, False

    # ------------------------------------------------------------------
    # Microstructure / orderbook context
    # ------------------------------------------------------------------

    def _compute_micro_context(self, symbol: str) -> Optional[MicroContext]:
        """
        Build microcontext from 1m OHLCV + order book.
        """
        try:
            # 1m bars for vol/trend
            bars = self.client.get_ohlcv(symbol, "1m", limit=60)
            if not bars:
                self.logger.debug(f"[{symbol}] no 1m candles")
                return None

            closes = np.array([b[4] for b in bars], dtype=float)
            times = np.array([b[0] for b in bars], dtype=float)

            mid_price = float(closes[-1])
            rets = np.diff(np.log(closes))
            vol = float(np.std(rets[-30:])) if len(rets) >= 30 else float(np.std(rets))

            # local trend via simple linear regression on last ~30 bars
            N = min(30, len(closes) - 1)
            x = np.arange(N)
            y = closes[-N:]
            coef = np.polyfit(x, y, 1)
            slope_raw = float(coef[0])
            local_trend = slope_raw / y[-1]

            # order book
            ob = self.client.get_order_book(symbol)
            bids = ob.get("bids", [])
            asks = ob.get("asks", [])
            if not bids or not asks:
                self.logger.debug(f"[{symbol}] empty order book")
                return None

            # --- Wire LearningEngine orderbook feed (observer-only, fire-and-forget) ---
            try:
                ts_now = time.time()
                # Convert [[price, size], ...] to [(price, size), ...] tuples
                bids_tuples = [(float(b[0]), float(b[1])) for b in bids[:20]]
                asks_tuples = [(float(a[0]), float(a[1])) for a in asks[:20]]
                self.learning_engine.on_orderbook(symbol, ts_now, bids_tuples, asks_tuples)
            except Exception:
                pass  # Fail silently - observer only, must not affect trading

            best_bid, best_ask = float(bids[0][0]), float(asks[0][0])
            spread_bps = (best_ask - best_bid) / mid_price * 1e4

            bid_vol = sum([b[1] for b in bids[:10]])
            ask_vol = sum([a[1] for a in asks[:10]])
            if bid_vol + ask_vol > 0:
                of_imbalance = float((bid_vol - ask_vol) / (bid_vol + ask_vol))
            else:
                of_imbalance = 0.0

            # spoofing: big walls vs median size near top of book
            sizes = np.array([b[1] for b in bids[:10]] + [a[1] for a in asks[:10]])
            if len(sizes) > 0:
                med = float(np.median(sizes))
                max_size = float(np.max(sizes))
                if med == 0:
                    spoof_score = 0.0
                else:
                    spoof_score = max(0.0, min(1.0, (max_size / med - 1.0) / 10.0))
            else:
                spoof_score = 0.0

            # keep raw OB snapshot for future RNN training
            snapshot = {
                "t": datetime.now(timezone.utc),
                "mid": mid_price,
                "bids": bids[:20],
                "asks": asks[:20],
                "of_imbalance": of_imbalance,
                "spoof_score": spoof_score,
            }
            self.orderbook_history[symbol].append(snapshot)

            return MicroContext(
                symbol=symbol,
                mid_price=mid_price,
                local_trend=local_trend,
                vol_norm=vol,
                of_imbalance=of_imbalance,
                spoof_score=spoof_score,
                spread_bps=spread_bps,
            )
        except Exception as e:
            self.logger.error(f"[{symbol}] micro context error: {e}", exc_info=True)
            return None

    # ------------------------------------------------------------------
    # ML scoring + signal construction
    # ------------------------------------------------------------------

    def _create_core_signal(
        self, symbol: str, micro: MicroContext, regime_state: str
    ) -> Optional[CoreSignal]:
        """
        Build feature vector, score via DT/RNN (if available), and return CoreSignal.
        """
        macro = self.macro_ctx

        # direction bias from panels + micro trend
        dir_score = 0.0
        if macro.btc_oil_state.startswith("Continuation"):
            dir_score += 0.3
        if macro.spy_dxy_state.startswith("Risk-On"):
            dir_score += 0.2
        if macro.spy_dxy_cross_flag:
            dir_score -= 0.5
        if micro.local_trend > 0:
            dir_score += 0.2
        elif micro.local_trend < 0:
            dir_score -= 0.2

        direction = "long" if dir_score >= 0 else "short"

        # base confidence from magnitude of dir_score & macro extremes
        base_conf = min(0.99, 0.55 + abs(dir_score))
        base_conf += (abs(macro.btc_oil_score - 50.0) / 200.0)
        base_conf += (abs(macro.spy_dxy_score - 50.0) / 200.0)

        # penalise for spoofiness / wide spreads
        base_conf *= (1.0 - 0.3 * micro.spoof_score)
        if micro.spread_bps > 5.0:
            base_conf *= 0.9

        # feature vector for ML models
        feat = {
            "btc_oil_score": macro.btc_oil_score,
            "btc_oil_slope": macro.btc_oil_slope,
            "spy_dxy_score": macro.spy_dxy_score,
            "spy_dxy_slope": macro.spy_dxy_slope,
            "of_imbalance": micro.of_imbalance,
            "spoof_score": micro.spoof_score,
            "vol_norm": micro.vol_norm,
            "local_trend": micro.local_trend,
            "regime_idx": MarkovRegimeModel.STATES.index(regime_state),
            "hour_utc": datetime.now(timezone.utc).hour,
        }

        dt_proba = None
        rnn_proba = None

        X = np.array(
            [
                [
                    feat["btc_oil_score"],
                    feat["btc_oil_slope"],
                    feat["spy_dxy_score"],
                    feat["spy_dxy_slope"],
                    feat["of_imbalance"],
                    feat["spoof_score"],
                    feat["vol_norm"],
                    feat["local_trend"],
                    feat["regime_idx"],
                    feat["hour_utc"],
                ]
            ],
            dtype=float,
        )

        if self.dt_model is not None:
            try:
                proba = self.dt_model.predict_proba(X)[0]
                # assume binary [prob_down, prob_up]
                dt_proba = float(proba[1] if direction == "long" else proba[0])
            except Exception as e:
                self.logger.warning(f"DT model error: {e}", exc_info=True)

        if self.rnn_model is not None:
            try:
                # you will adapt this to your actual RNN API
                rnn_proba = float(self.rnn_model.predict_proba(X)[0])
            except Exception as e:
                self.logger.warning(f"RNN model error: {e}", exc_info=True)

        # combine confidences
        conf = base_conf
        if dt_proba is not None:
            conf = 0.6 * conf + 0.4 * dt_proba
        if rnn_proba is not None:
            conf = 0.5 * conf + 0.5 * rnn_proba

        # scenario penalty: if this macro/scenario historically bad, shrink
        scenario_key = (
            regime_state,
            int(macro.btc_oil_score // 10),
            int(macro.spy_dxy_score // 10),
            int(feat["hour_utc"]),
        )
        stats = self.scenario_stats.get(scenario_key)
        if stats and stats["trades"] > 20:
            wr = stats["wins"] / stats["trades"]
            if wr < 0.4:
                conf *= 0.8
            elif wr > 0.7:
                conf *= 1.05

        conf = max(0.0, min(0.99, conf))

        # gating against fees – require expected move > 2*fees
        # quick proxy: expected move ~ conf * vol_norm
        exp_move = conf * micro.vol_norm
        round_trip_fee = 2 * self.fee_bps / 1e4  # two sides
        if exp_move < round_trip_fee * 1.2:
            self.logger.debug(
                f"[{symbol}] edge below fees (exp_move={exp_move:.5f}, fees={round_trip_fee:.5f})"
            )
            return None

        # final threshold – dynamic
        base_threshold = self._compute_quality_threshold()
        # Integration Point 2: Multiply threshold by LearningEngine multiplier
        threshold_multiplier = self.learning_engine.threshold_multiplier(symbol)
        threshold = base_threshold * threshold_multiplier
        if conf < threshold:
            self.logger.debug(
                f"[{symbol}] conf {conf:.2f} < threshold {threshold:.2f}, skip"
            )
            return None

        meta = {
            "dir_score": dir_score,
            "base_conf": base_conf,
            "dt_proba": dt_proba,
            "rnn_proba": rnn_proba,
            "local_trend": micro.local_trend,
            "mid_price": micro.mid_price,
            "timestamp": datetime.now(timezone.utc).timestamp(),  # Entry timestamp for LearningEngine
        }

        signal = CoreSignal(
            symbol=symbol,
            direction=direction,
            confidence=conf,
            regime_state=regime_state,
            macro=macro,
            micro=micro,
            features=feat,
            metadata=meta,
        )

        # Integration Point 1: Enrich signal with LearningEngine
        signal_dict = {
            "symbol": symbol,
            "direction": direction,
            "confidence": conf,
            "regime_state": regime_state,
            "features": feat,
            "metadata": meta
        }
        enriched_signal = self.learning_engine.enrich_signal(symbol, signal_dict)
        
        # Block new entries if LearningEngine recommends stand down
        learning_data = enriched_signal.get("learning", {})
        if learning_data.get("stand_down", False):
            self.logger.info(
                f"[{symbol}] LearningEngine stand_down: {learning_data.get('notes', 'No reason given')}"
            )
            return None

        self.logger.info(
            f"[{symbol}] signal: dir={direction} conf={conf:.2f} regime={regime_state} "
            f"btc/oil={macro.btc_oil_score:.1f} spy/dxy={macro.spy_dxy_score:.1f} "
            f"spoof={micro.spoof_score:.2f} imb={micro.of_imbalance:.2f} "
            f"lwi={learning_data.get('lwi', 0):.2f} egi={learning_data.get('egi', 0):.2f}"
        )

        return signal

    def _compute_quality_threshold(self) -> float:
        """
        Adaptive threshold based on daily trade count & simple performance stats.
        """
        base = 0.7

        # behind/ahead target (100k trades/year ~ 274/day)
        daily_target = 274
        behind_ratio = (
            (daily_target - self.trades_today) / daily_target
            if daily_target > 0
            else 0.0
        )
        if behind_ratio > 0.3:
            base -= 0.05
        elif self.trades_today > daily_target * 1.2:
            base += 0.05

        # performance tweaks
        if self.win_rate > 0.75 and self.profit_factor > 2.0:
            base += 0.03
        elif self.win_rate < 0.55 or self.profit_factor < 1.0:
            base -= 0.05

        # drawdown guard
        if self.max_intraday_drawdown > 0.08:
            base += 0.1

        return max(0.55, min(0.9, base))

    # ------------------------------------------------------------------
    # Execution + dynamic leverage
    # ------------------------------------------------------------------

    def _maybe_execute_signal(self, signal: CoreSignal) -> bool:
        """
        Size & place a Hyperliquid order for a given signal.
        Includes:
          - equity-based sizing
          - macro-extreme leverage scaling
          - spoof / spread risk trims
          - fee-aware gating already done before
        """
        try:
            side = "buy" if signal.direction == "long" else "sell"

            bal = self.client.get_balance()
            if bal is None:
                self.logger.warning("Cannot size trade: get_balance() returned None.")
                return False

            equity = float(bal.get("equity", 0.0)) if isinstance(bal, dict) else float(bal)
            if equity <= 0:
                self.logger.warning("Cannot size trade: equity <= 0.")
                return False

            qty, leverage, risk_frac = self._size_trade(signal, equity)
            if qty <= 0:
                self.logger.warning("Sized quantity <= 0, skipping trade.")
                return False

            # Best-effort leverage set
            try:
                if hasattr(self.client, "set_leverage"):
                    self.client.set_leverage(signal.symbol, leverage)
            except Exception as e:
                self.logger.warning(f"set_leverage failed: {e}", exc_info=True)

            self.logger.info(
                f"[EXEC] {side.upper()} {signal.symbol} qty={qty:.6f} lev={leverage} "
                f"risk={risk_frac*100:.2f}% conf={signal.confidence:.2f}"
            )

            resp = self.client.place_order(
                symbol=signal.symbol,
                side=side,
                qty=qty,
                order_type="market",
                leverage=leverage,
                reduce_only=False,
                metadata={
                    "direction": signal.direction,
                    "confidence": signal.confidence,
                    "features": signal.features,
                    "meta": signal.metadata,
                    "risk_frac": risk_frac,
                },
            )

            # --- Wire LearningEngine order event (observer-only, fire-and-forget) ---
            try:
                event_type = "market_new"  # Market order placed
                self.learning_engine.on_order_event(signal.symbol, time.time(), event_type)
            except Exception:
                pass  # Fail silently - observer only, must not affect trading

            if not resp or resp.get("status") != "ok":
                self.logger.warning(f"[EXEC] order failed for {signal.symbol}: {resp}")
                return False

            # init BE state for this leg
            key = self._be_key(signal.symbol, side)
            self._be_state[key] = {
                "entry_price": signal.micro.mid_price,
                "armed": False,
                "direction": signal.direction,
                "timestamp": datetime.now(timezone.utc),
                "original_signal": signal,
            }

            return True

        except Exception as e:
            self.logger.error(f"_maybe_execute_signal error: {e}", exc_info=True)
            return False

    def _size_trade(
        self, signal: CoreSignal, equity: float
    ) -> Tuple[float, int, float]:
        """
        Decide position size & leverage.

        - Base risk: ~0.75% of equity per trade.
        - Macro extremes (BTC/Oil, SPY/DXY) → scale up.
        - Spoofiness / wide spreads → scale down.
        - Ryoscaling with confidence so best setups hit harder.
        """
        macro = signal.macro
        micro = signal.micro

        # --- 1. Base risk fraction ---
        base_risk_frac = self.BASE_RISK_FRACTION

        # --- 2. Macro extremes: when price at extremes we push leverage/risk ---
        macro_extreme = self._macro_extreme(macro)

        risk_frac = base_risk_frac * (1.0 + 1.5 * macro_extreme)

        # If SPY/DXY actively risk-off / cross warning → throttle
        if macro.spy_dxy_state.startswith("Risk-Off") or macro.spy_dxy_cross_flag:
            risk_frac *= 0.4

        # spoofing & spread trim
        risk_frac *= (1.0 - 0.4 * micro.spoof_score)
        if micro.spread_bps > 8.0:
            risk_frac *= 0.7

        # confidence scaling (0.6..1.4x)
        risk_frac *= (0.6 + 0.8 * (signal.confidence - 0.5) / 0.5)

        # clamp to sensible bounds for a high-risk book
        risk_frac = float(max(self.MIN_RISK_FRACTION, min(self.MAX_RISK_FRACTION, risk_frac)))

        notional_usd = equity * risk_frac
        price = signal.micro.mid_price or 1.0
        qty = notional_usd / price

        # --- leverage ---
        base_lev = 4.0
        lev = base_lev + 10.0 * macro_extreme + 5.0 * (signal.confidence - 0.7)
        if macro.spy_dxy_state.startswith("Risk-Off"):
            lev *= 0.5

        lev = int(max(self.MIN_LEVERAGE, min(self.MAX_LEVERAGE, lev)))

        return qty, lev, risk_frac

    def _macro_extreme(self, macro: MacroContext) -> float:
        """Return 0-1 measure of how 'extreme' macro conditions are."""
        btc_extreme = max(0.0, (macro.btc_oil_score - 70) / 30) if macro.btc_oil_score > 70 else max(0.0, (30 - macro.btc_oil_score) / 30)
        spy_extreme = max(0.0, (macro.spy_dxy_score - 70) / 30) if macro.spy_dxy_score > 70 else max(0.0, (30 - macro.spy_dxy_score) / 30)
        return max(btc_extreme, spy_extreme)

    def _be_key(self, symbol: str, side: str, entry_price: float = None) -> str:
        """Generate unique key for BE state tracking.
        
        Includes entry_price to prevent collisions when multiple entries exist
        for the same symbol/direction.
        """
        if entry_price is not None:
            return f"{symbol}_{side}_{entry_price:.6f}"
        return f"{symbol}_{side}"

    def _manage_open_positions(self):
        """
        Periodically:
          - Arm BE once trade decently in profit.
          - Hard stop if loss too large.
          - Take partials at strong profit.
        Uses HyperliquidClient.get_positions() abstraction.
        """
        try:
            positions = self.client.get_positions() or []
        except Exception as e:
            self.logger.error(f"get_positions error: {e}", exc_info=True)
            return

        if not positions:
            return

        for pos in positions:
            try:
                size = float(pos.get("positionSize", 0.0) or 0.0)
                if size <= 0:
                    continue

                coin = pos.get("coin") or pos.get("asset") or pos.get("symbol", "")
                if not coin:
                    continue

                # try to re-map to our symbol format
                symbol = f"{coin}USDT" if "USDT" not in coin and "-USD" not in coin else coin

                entry = float(pos.get("entryPx") or pos.get("entry_price") or 0.0)
                if entry <= 0:
                    continue

                # Define all required variables from position object
                price = float(pos.get("markPx") or pos.get("mark_price") or pos.get("current_price") or entry)
                direction = "long" if size > 0 else "short"
                pnl_pct = (price - entry) / entry if direction == "long" else (entry - price) / entry
                
                # Get leverage for PnL calculation
                leverage = float(pos.get("leverage", 1.0))
                pnl_pct_lev = pnl_pct * leverage
                
                # Get BE state and key
                side = "buy" if direction == "long" else "sell"
                key = self._be_key(symbol, side)
                be_state = self._be_state.get(key)
                
                # Get original signal for this position (if available)
                original_signal = be_state.get("original_signal") if be_state else None

                # thresholds (raw move)
                be_trigger = self.BE_TRIGGER
                tp_trigger = self.TP_TRIGGER
                sl_trigger = self.SL_TRIGGER

                # --- BE logic ---
                if be_state is not None:
                    if not be_state.get("armed") and pnl_pct > be_trigger:
                        be_state["armed"] = True
                        be_state["be_price"] = entry
                        self.logger.info(f"[{symbol}] BE armed at {entry:.2f}")
                    elif be_state.get("armed") and pnl_pct <= 0.0:
                        # hit BE or slightly below → full close
                        self.logger.info(
                            f"[{symbol}] BE exit at {price:.2f}, pnl={pnl_pct_lev*100:.2f}%"
                        )
                        self.client.close_position(symbol)
                        # Wire LearningEngine trade event (observer-only)
                        try:
                            self.learning_engine.on_order_event(symbol, time.time(), "trade")
                        except Exception:
                            pass
                        self._record_trade_result(pnl_pct_lev, direction, original_signal)
                        self._be_state.pop(key, None)
                        continue

                # --- Hard SL ---
                if pnl_pct < sl_trigger:
                    self.logger.info(
                        f"[{symbol}] STOP LOSS: pnl={pnl_pct_lev*100:.2f}%"
                    )
                    self.client.close_position(symbol)
                    # Wire LearningEngine trade event (observer-only)
                    try:
                        self.learning_engine.on_order_event(symbol, time.time(), "trade")
                    except Exception:
                        pass
                    self._record_trade_result(pnl_pct_lev, direction, original_signal)
                    self._be_state.pop(key, None)
                    continue

                # --- Take Profit logic ---
                if pnl_pct > tp_trigger:
                    # Take partial profit (half position)
                    side_close = "sell" if direction == "long" else "buy"
                    qty_close = abs(size) * 0.5
                    
                    self.logger.info(
                        f"[{symbol}] TAKE PROFIT: partial close {qty_close:.6f} at {price:.2f}, pnl={pnl_pct_lev*100:.2f}%"
                    )
                    
                    self.client.place_order(
                        symbol=symbol,
                        side=side_close,
                        qty=qty_close,
                        order_type="market",
                        reduce_only=True,
                    )
                    # Wire LearningEngine trade event (observer-only)
                    try:
                        self.learning_engine.on_order_event(symbol, time.time(), "trade")
                    except Exception:
                        pass
                    # approximate realized on half
                    self._record_trade_result(pnl_pct_lev * 0.5, direction, original_signal)
                    # leave rest running with BE armed
                    if be_state is None:
                        self._be_state[key] = {
                            "entry_price": entry,
                            "armed": True,
                            "be_price": entry,
                            "direction": direction,
                            "timestamp": datetime.now(timezone.utc),
                            "original_signal": original_signal,
                        }
                    else:
                        be_state["armed"] = True
                        be_state["be_price"] = entry

            except Exception as e:
                self.logger.error(f"Error managing position {pos}: {e}", exc_info=True)

    # ... (rest of the code remains the same)
    def _record_trade_result(
        self,
        pnl_pct_lev: float,
        direction: str,
        signal: Optional[CoreSignal],
    ):
        """
        Update intraday performance + scenario stats.
        `pnl_pct_lev` is % return on equity (levered).
        """
        self.trades_today += 1
        self.pnl_today += pnl_pct_lev

        if pnl_pct_lev > 0:
            self.gross_profit += pnl_pct_lev
        elif pnl_pct_lev < 0:
            self.gross_loss += pnl_pct_lev

        # win rate
        wins = getattr(self, "_wins_today", 0)
        if pnl_pct_lev > 0:
            wins += 1
        self._wins_today = wins

        if self.trades_today > 0:
            self.win_rate = wins / self.trades_today
        if self.gross_loss < 0:
            self.profit_factor = self.gross_profit / abs(self.gross_loss)
        self.avg_trade_return = (
            self.pnl_today / self.trades_today if self.trades_today > 0 else 0.0
        )

        # scenario learning
        if signal is not None:
            macro = signal.macro
            scenario_key = (
                signal.regime_state,
                int(macro.btc_oil_score // 10),
                int(macro.spy_dxy_score // 10),
                datetime.now(timezone.utc).hour,
            )
            stats = self.scenario_stats[scenario_key]
            stats["trades"] += 1
            if pnl_pct_lev > 0:
                stats["wins"] += 1
            stats["pnl_sum"] += pnl_pct_lev
            
            # Integration Point 3: Notify LearningEngine of trade close
            try:
                outcome = TradeOutcome(
                    ts_open=signal.metadata.get("timestamp", datetime.now(timezone.utc).timestamp()),
                    ts_close=datetime.now(timezone.utc).timestamp(),
                    symbol=signal.symbol,
                    side=direction,
                    pnl=pnl_pct_lev,
                    ret=pnl_pct_lev,  # Using levered return as return
                    regime=signal.regime_state,
                    entry_features=signal.features,
                    exit_features={}  # Could be populated with exit conditions if available
                )
                self.learning_engine.on_trade_closed(outcome)
            except Exception as e:
                self.logger.error(f"LearningEngine trade close notification failed: {e}", exc_info=True)

    def _update_equity_drawdown(self):
        """
        Track intraday max drawdown off starting equity.
        """
        try:
            bal = self.client.get_balance()
            if bal is None:
                return
            equity = float(bal.get("equity", 0.0)) if isinstance(bal, dict) else float(bal)
            if equity <= 0:
                return

            if self.equity_start_of_day is None:
                self.equity_start_of_day = equity

            peak = max(self.equity_start_of_day, getattr(self, "_equity_peak", equity))
            self._equity_peak = max(peak, equity)
            dd = (equity - self._equity_peak) / self._equity_peak
            self.max_intraday_drawdown = min(self.max_intraday_drawdown, dd)
        except Exception as e:
            self.logger.error(f"_update_equity_drawdown error: {e}", exc_info=True)

    def _reset_daily_state(self, now: datetime):
        """
        Called when UTC date rolls.
        """
        self.logger.info("Daily reset for AutoMLHyperliquidTrader.")
        self.day_start = now.date()
        self.trades_today = 0
        self.pnl_today = 0.0
        self.win_rate = 0.0
        self.profit_factor = 1.0
        self.avg_trade_return = 0.0
        self.gross_profit = 0.0
        self.gross_loss = 0.0
        self._wins_today = 0
        self.equity_start_of_day = None
        self.max_intraday_drawdown = 0.0
        self._be_state = {}

    def _log_performance_summary(self):
        try:
            self.logger.info("===== HYPERLIQUID TRADER PERFORMANCE =====")
            self.logger.info(f"Trades today: {self.trades_today}")
            self.logger.info(f"PnL today (%% on equity): {self.pnl_today*100:.2f}%")
            self.logger.info(f"Win rate: {self.win_rate*100:.2f}%")
            self.logger.info(f"Profit factor: {self.profit_factor:.2f}")
            self.logger.info(f"Avg trade return: {self.avg_trade_return*100:.3f}%")
            self.logger.info(
                f"Max intraday drawdown: {self.max_intraday_drawdown*100:.2f}%"
            )
        except Exception as e:
            self.logger.error(f"_log_performance_summary error: {e}", exc_info=True)


