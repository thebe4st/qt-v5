# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401
# isort: skip_file
# --- Do not remove these imports ---
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from pandas import DataFrame
from typing import Optional, Union

from freqtrade.strategy import (
    IStrategy,
    Trade,
    Order,
    PairLocks,
    informative,
    BooleanParameter,
    CategoricalParameter,
    DecimalParameter,
    IntParameter,
    RealParameter,
    timeframe_to_minutes,
    timeframe_to_next_date,
    timeframe_to_prev_date,
    merge_informative_pair,
    stoploss_from_absolute,
    stoploss_from_open,
)

# --------------------------------
# Add custom indicators
from indicators.reversal_confirmations import ReversalConfirmation
from indicators.double_top_bottom import DoubleTopBottom
from indicators.three_push_wedge import ThreePushWedge

import talib.abstract as ta
from technical import qtpylib


class ReversalStrategy(IStrategy):
    """
    Reversal Strategy - QuantVue
    整合三个反转指标的综合交易策略
    
    信号来源：
    1. 反转确认指标 (ReversalConfirmation)
    2. 双顶/双底指标 (DoubleTopBottom)
    3. 三推契型指标 (ThreePushWedge)
    
    策略逻辑：
    - 多头入场：任意两个指标发出买入信号
    - 空头入场：任意两个指标发出卖出信号
    - 出场：单一指标反向信号或达到ROI目标
    """

    INTERFACE_VERSION = 3

    can_short: bool = True

    minimal_roi = {
        "120": 0.0,
        "60": 0.015,
        "30": 0.025,
        "0": 0.04,
    }

    stoploss = -0.03

    trailing_stop = True
    trailing_only_offset_is_reached = True
    trailing_stop_positive = 0.01
    trailing_stop_positive_offset = 0.02

    timeframe = "5m"

    process_only_new_candles = True

    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    startup_candle_count: int = 100

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }

    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    lookback = IntParameter(low=20, high=80, default=50, space="buy", optimize=True, load=True)
    signal_threshold = IntParameter(low=1, high=3, default=2, space="buy", optimize=True, load=True)
    enable_wedge = BooleanParameter(default=False, space="buy", optimize=True, load=True)    

    plot_config = {
        "main_plot": {
            "upper_channel": {"color": "green"},
            "lower_channel": {"color": "red"},
            "mean_line": {"color": "orange"},
        },
        "subplots": {
            "Signals": {
                "rc_up_signal": {"color": "green"},
                "rc_dn_signal": {"color": "red"},
                "dtb_up_signal": {"color": "blue"},
                "dtb_dn_signal": {"color": "purple"},
                "wedge_signal": {"color": "yellow"},
            },
        },
    }

    def informative_pairs(self):
        return []

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        lb = self.lookback.value

        rc = ReversalConfirmation(dataframe, lookback=lb)
        dataframe = rc.calculate()
        
        dataframe.rename(columns={
            'up_signal': 'rc_up_signal',
            'dn_signal': 'rc_dn_signal',
            'upper_channel': 'rc_upper_channel',
            'lower_channel': 'rc_lower_channel',
            'mean_line': 'rc_mean_line',
            'dn_rv': 'rc_dn_rv',
            'up_rv': 'rc_up_rv'
        }, inplace=True)

        dtb = DoubleTopBottom(dataframe, lookback=lb)
        dataframe = dtb.calculate()
        
        dataframe.rename(columns={
            'up_signal': 'dtb_up_signal',
            'dn_signal': 'dtb_dn_signal',
            'upper_channel': 'dtb_upper_channel',
            'lower_channel': 'dtb_lower_channel',
            'mean_line': 'dtb_mean_line',
            'dn_rv': 'dtb_dn_rv',
            'up_rv': 'dtb_up_rv'
        }, inplace=True)

        if self.enable_wedge.value:
            tpw = ThreePushWedge(dataframe, lookback=lb, min_pushes=3, threshold=0.3)
            dataframe = tpw.calculate()
        else:
            dataframe['wedge_signal'] = False
            dataframe['wedge_direction'] = None

        dataframe['upper_channel'] = dataframe[['rc_upper_channel', 'dtb_upper_channel']].max(axis=1)
        dataframe['lower_channel'] = dataframe[['rc_lower_channel', 'dtb_lower_channel']].min(axis=1)
        dataframe['mean_line'] = (dataframe['rc_mean_line'] + dataframe['dtb_mean_line']) / 2

        dataframe['buy_signal_count'] = (
            dataframe['rc_up_signal'].astype(int) +
            dataframe['dtb_up_signal'].astype(int) +
            ((dataframe['wedge_signal'] & (dataframe['wedge_direction'] == 'long')) if self.enable_wedge.value else 0)
        )
        
        dataframe['sell_signal_count'] = (
            dataframe['rc_dn_signal'].astype(int) +
            dataframe['dtb_dn_signal'].astype(int) +
            ((dataframe['wedge_signal'] & (dataframe['wedge_direction'] == 'short')) if self.enable_wedge.value else 0)
        )

        dataframe["rsi"] = ta.RSI(dataframe)
        dataframe["volume_mean"] = dataframe["volume"].rolling(window=20).mean()
        
        dataframe["adx"] = ta.ADX(dataframe)
        dataframe["plus_di"] = ta.PLUS_DI(dataframe)
        dataframe["minus_di"] = ta.MINUS_DI(dataframe)

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        threshold = self.signal_threshold.value

        dataframe.loc[
            (
                (dataframe['buy_signal_count'] >= threshold)
                & (dataframe["rsi"] < 60)
                # & (dataframe["adx"] < 25)
                & (dataframe["minus_di"] < dataframe["plus_di"])
                & (dataframe["volume"] > dataframe["volume_mean"] * 0.5)
                & (dataframe["volume"] > 0)
            ),
            "enter_long",
        ] = 1

        dataframe.loc[
            (
                (dataframe['sell_signal_count'] >= threshold)
                & (dataframe["rsi"] > 40)
                # & (dataframe["adx"] < 25)
                & (dataframe["plus_di"] < dataframe["minus_di"])
                & (dataframe["volume"] > dataframe["volume_mean"] * 0.5)
                & (dataframe["volume"] > 0)
            ),
            "enter_short",
        ] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                (dataframe['sell_signal_count'] >= 2)
                & (dataframe["rsi"] > 75)
                & (dataframe["volume"] > 0)
            ),
            "exit_long",
        ] = 1

        dataframe.loc[
            (
                (dataframe['buy_signal_count'] >= 2)
                & (dataframe["rsi"] < 25)
                & (dataframe["volume"] > 0)
            ),
            "exit_short",
        ] = 1

        return dataframe
