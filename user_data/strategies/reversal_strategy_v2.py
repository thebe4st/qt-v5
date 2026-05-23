# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401
# isort: skip_file
# --- Do not remove these imports ---
import numpy as np
import pandas as pd
import logging
from datetime import datetime, timedelta, timezone
from pandas import DataFrame
from typing import Optional, Union, Dict, Any

logger = logging.getLogger(__name__)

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

from indicators.reversal_confirmations import ReversalConfirmation
from indicators.double_top_bottom import DoubleTopBottom
from indicators.three_push_wedge import ThreePushWedge

import talib.abstract as ta
from technical import qtpylib


class ReversalStrategyV2(IStrategy):
    """
    Reversal Strategy V2 - QuantVue
    基于入场K线的动态止盈止损策略
    
    止盈止损规则（空单示例）：
    - level_minus_1: 强制止损离场
    - level_0: 补仓，止损设为level_0_5
    - level_0_333: 在level_1强制离场
    - level_0_5: 在level_2强制离场
    - level_2: 止损提高至level_1
    - level_2_6: 止盈50%，剩余移动止盈
    """

    INTERFACE_VERSION = 3

    can_short: bool = True

    minimal_roi = {
        "0": 0.0,
    }

    stoploss = -0.20

    trailing_stop = False

    timeframe = "5m"

    process_only_new_candles = True

    use_exit_signal = True
    use_custom_stoploss=True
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

    def __init__(self, config: dict):
        super().__init__(config)
        self.trade_data: Dict[int, Dict[str, Any]] = {}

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
        return dataframe

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float,
                           rate: float, time_in_force: str, **kwargs) -> bool:
        
        trade = kwargs.get('trade')
        if trade:
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            
            if trade.is_short:
                levels = self._calculate_levels_short(dataframe, trade)
            else:
                levels = self._calculate_levels_long(dataframe, trade)
            
            self.trade_data[trade.id] = {
                'levels': levels,
                'state': 'active',
                'stop_level': levels['level_minus_1'],
                'added_position': False,
                'partial_exited': False,
            }
        
        return True

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                       current_rate: float, current_profit: float, **kwargs) -> Optional[float]:
        
        if trade.id not in self.trade_data:
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if trade.is_short:
                levels = self._calculate_levels_short(dataframe, trade)
            else:
                levels = self._calculate_levels_long(dataframe, trade)
            self.trade_data[trade.id] = {
                'levels': levels,
                'state': 'active',
                'stop_level': levels['level_minus_1'],
                'added_position': False,
                'partial_exited': False,
            }
        
        trade_info = self.trade_data[trade.id]
        levels = trade_info['levels']
        
        if trade.is_short:
            if current_rate >= levels['level_minus_1']:
                return 0.0
            
            if current_rate <= levels['level_2']:
                new_stop_rate = levels['level_1']
                stop_loss_pct = (new_stop_rate - trade.open_rate) / trade.open_rate
                return stop_loss_pct
            
            if current_rate <= levels['level_0']:
                new_stop_rate = levels['level_0_5']
                stop_loss_pct = (new_stop_rate - trade.open_rate) / trade.open_rate
                return stop_loss_pct
        else:
            if current_rate <= levels['level_minus_1']:
                return 0.0
            
            if current_rate >= levels['level_2']:
                new_stop_rate = levels['level_1']
                stop_loss_pct = (new_stop_rate - trade.open_rate) / trade.open_rate
                return stop_loss_pct
            
            if current_rate >= levels['level_0']:
                new_stop_rate = levels['level_0_5']
                stop_loss_pct = (new_stop_rate - trade.open_rate) / trade.open_rate
                return stop_loss_pct
        
        return None

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                   current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        
        logger.debug(f"[{pair}] Trade {trade.id} custom_exit - is_short={trade.is_short}, current_rate={current_rate:.2f}, current_profit={current_profit:.2%}")
        
        if trade.id not in self.trade_data:
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if trade.is_short:
                levels = self._calculate_levels_short(dataframe, trade)
            else:
                levels = self._calculate_levels_long(dataframe, trade)
            self.trade_data[trade.id] = {
                'levels': levels,
                'state': 'active',
                'stop_level': levels['level_minus_1'],
                'added_position': False,
                'partial_exited': False,
            }
            logger.info(f"[{pair}] Trade {trade.id} initialized levels (short={trade.is_short}):")
            logger.info(f"  range_size: {levels['range_size']:.4f}")
            if trade.is_short:
                logger.info(f"  level_minus_1(止损): {levels['level_minus_1']:.2f}")
                logger.info(f"  level_0(上轨/补仓位): {levels['level_0']:.2f}")
                logger.info(f"  level_0_5(半位): {levels['level_0_5']:.2f}")
                logger.info(f"  level_1(前低/目标1): {levels['level_1']:.2f}")
                logger.info(f"  level_2(目标2): {levels['level_2']:.2f}")
                logger.info(f"  level_2_6(止盈50%): {levels['level_2_6']:.2f}")
            else:
                logger.info(f"  level_minus_1(止损): {levels['level_minus_1']:.2f}")
                logger.info(f"  level_0(下轨/补仓位): {levels['level_0']:.2f}")
                logger.info(f"  level_0_5(半位): {levels['level_0_5']:.2f}")
                logger.info(f"  level_1(前高/目标1): {levels['level_1']:.2f}")
                logger.info(f"  level_2(目标2): {levels['level_2']:.2f}")
                logger.info(f"  level_2_6(止盈50%): {levels['level_2_6']:.2f}")
        
        trade_info = self.trade_data[trade.id]
        levels = trade_info['levels']
        state = trade_info.get('state', 'active')
        
        logger.debug(f"[{pair}] Trade {trade.id} custom_exit - current_rate: {current_rate:.2f}, state: {state}")
        logger.debug(f"[{pair}] Levels: L-1={levels['level_minus_1']:.2f}, L0={levels['level_0']:.2f}, "
                     f"L0.5={levels['level_0_5']:.2f}, L1={levels['level_1']:.2f}, "
                     f"L2={levels['level_2']:.2f}, L2.6={levels['level_2_6']:.2f}")
        
        if trade.is_short:
            logger.debug(f"[{pair}] Short check: current_rate={current_rate:.2f} <= level_2_6={levels['level_2_6']:.2f} ? {current_rate <= levels['level_2_6']}")
            if current_rate <= levels['level_2_6'] and not trade_info.get('partial_exited', False):
                logger.info(f"[{pair}] Trade {trade.id} -> partial_exit_50 (price: {current_rate:.2f} <= level_2_6: {levels['level_2_6']:.2f})")
                trade_info['partial_exited'] = True
                return 'partial_exit_50'
            
            logger.debug(f"[{pair}] Short check: current_rate={current_rate:.2f} <= level_2={levels['level_2']:.2f} ? {current_rate <= levels['level_2']}")
            if current_rate <= levels['level_2']:
                logger.info(f"[{pair}] Trade {trade.id} -> exit_at_level_2 (price: {current_rate:.2f} <= level_2: {levels['level_2']:.2f})")
                trade_info['state'] = 'target_2'
                return 'exit_at_level_2'
            
            logger.debug(f"[{pair}] Short check: current_rate={current_rate:.2f} <= level_0_5={levels['level_0_5']:.2f} ? {current_rate <= levels['level_0_5']}, state={state}")
            if current_rate <= levels['level_0_5'] and state != 'target_1':
                logger.info(f"[{pair}] Trade {trade.id} -> exit_at_level_1 (price: {current_rate:.2f} <= level_0_5: {levels['level_0_5']:.2f})")
                trade_info['state'] = 'target_1'
                return 'exit_at_level_1'
            
            logger.debug(f"[{pair}] Short check: current_rate={current_rate:.2f} <= level_0={levels['level_0']:.2f} ? {current_rate <= levels['level_0']}")
            if current_rate <= levels['level_0']:
                logger.info(f"[{pair}] Trade {trade.id} -> add_position (price: {current_rate:.2f} <= level_0: {levels['level_0']:.2f})")
                trade_info['state'] = 'add_position'
                return None
        else:
            if current_rate >= levels['level_2_6'] and not trade_info.get('partial_exited', False):
                trade_info['partial_exited'] = True
                return 'partial_exit_50'
            
            if current_rate >= levels['level_2']:
                trade_info['state'] = 'target_2'
                return 'exit_at_level_2'
            
            if current_rate >= levels['level_0_5'] and state != 'target_1':
                trade_info['state'] = 'target_1'
                return 'exit_at_level_1'
            
            if current_rate >= levels['level_0']:
                trade_info['state'] = 'add_position'
                return None
        
        return None

    def _calculate_levels_short(self, dataframe: DataFrame, trade: Trade) -> Dict[str, float]:
        try:
            entry_idx = dataframe.index.get_loc(trade.open_date)
        except KeyError:
            entry_idx = -1
        
        if entry_idx > 0:
            prev_candle = dataframe.iloc[entry_idx - 1]
        else:
            prev_candle = dataframe.iloc[-2] if len(dataframe) > 1 else dataframe.iloc[0]
        
        level_0 = dataframe['upper_channel'].iloc[entry_idx] if entry_idx >= 0 else dataframe['upper_channel'].iloc[-1]
        level_1 = prev_candle['low']
        
        range_size = level_0 - level_1
        
        if range_size <= 0:
            logger.warning(f"[{trade.pair}] Short trade {trade.id}: range_size={range_size} <= 0 (level_0={level_0}, level_1={level_1})")
            range_size = abs(range_size)
        
        logger.debug(f"[{trade.pair}] Short levels: level_0={level_0}, level_1={level_1}, range_size={range_size}")
        
        return {
            'level_minus_1': level_0 + range_size,
            'level_0': level_0,
            'level_0_333': level_0 - range_size * 0.333,
            'level_0_5': level_0 - range_size * 0.5,
            'level_0_666': level_0 - range_size * 0.666,
            'level_1': level_1,
            'level_2': level_0 - range_size * 2,
            'level_2_6': level_0 - range_size * 2.6,
            'level_3': level_0 - range_size * 3,
            'range_size': range_size,
        }

    def _calculate_levels_long(self, dataframe: DataFrame, trade: Trade) -> Dict[str, float]:
        try:
            entry_idx = dataframe.index.get_loc(trade.open_date)
        except KeyError:
            entry_idx = -1
        
        if entry_idx > 0:
            prev_candle = dataframe.iloc[entry_idx - 1]
        else:
            prev_candle = dataframe.iloc[-2] if len(dataframe) > 1 else dataframe.iloc[0]
        
        level_0 = dataframe['lower_channel'].iloc[entry_idx] if entry_idx >= 0 else dataframe['lower_channel'].iloc[-1]
        level_1 = prev_candle['high']
        
        range_size = level_1 - level_0
        
        return {
            'level_minus_1': level_0 - range_size,
            'level_0': level_0,
            'level_0_333': level_0 + range_size * 0.333,
            'level_0_5': level_0 + range_size * 0.5,
            'level_0_666': level_0 + range_size * 0.666,
            'level_1': level_1,
            'level_2': level_0 + range_size * 2,
            'level_2_6': level_0 + range_size * 2.6,
            'level_3': level_0 + range_size * 3,
            'range_size': range_size,
        }

    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                            current_rate: float, current_profit: float,
                            min_stake: float, max_stake: float, **kwargs) -> Optional[float]:
        
        if trade.id not in self.trade_data:
            return None
        
        trade_info = self.trade_data[trade.id]
        levels = trade_info['levels']
        
        if trade.is_short:
            if current_rate <= levels['level_0'] and not trade_info.get('added_position', False):
                trade_info['added_position'] = True
                return max_stake
        else:
            if current_rate >= levels['level_0'] and not trade_info.get('added_position', False):
                trade_info['added_position'] = True
                return max_stake
        
        return None

    def confirm_trade_exit(self, pair: str, trade: Trade, order_type: str, amount: float,
                          rate: float, time_in_force: str, **kwargs) -> bool:
        
        if trade.id in self.trade_data:
            trade_info = self.trade_data[trade.id]
            if trade_info.get('partial_exited', False):
                return True
        
        return True

    def on_trade_closed(self, trade: Trade, order: Order, **kwargs):
        if trade.id in self.trade_data:
            del self.trade_data[trade.id]
