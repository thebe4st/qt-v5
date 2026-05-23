# indicators/double_top_bottom.py
"""
Double Top/Bottom Indicator - QuantVue
双顶/双底反转确认指标

基于 TradingView 原版逻辑实现，保持算法完全等价

使用方法:
    from indicators.double_top_bottom import DoubleTopBottom
    
    # 在 populate_indicators 中
    dtb = DoubleTopBottom(dataframe, lookback=50)
    dataframe = dtb.calculate()
    
    # 使用生成的列:
    # - dataframe['upper_channel'] 上轨 (lookback周期最高价)
    # - dataframe['lower_channel'] 下轨 (lookback周期最低价)
    # - dataframe['mean_line']     均值线(EMA)
    # - dataframe['dn_rv']         下跌反转触发价 (双顶确认位)
    # - dataframe['up_rv']         上涨反转触发价 (双底确认位)
    # - dataframe['dn_signal']     双顶确认信号
    # - dataframe['up_signal']     双底确认信号
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple


class DoubleTopBottom:
    """
    双顶/双底反转确认指标
    
    核心逻辑：
    - dnRv: 在lookback周期内，最高价出现的那根K线的最低价（跌破此价位确认双顶）
    - upRv: 在lookback周期内，最低价出现的那根K线的最高价（突破此价位确认双底）
    - 信号触发后进入锁定状态，直到出现新的极值才重置，防止重复触发
    """
    
    def __init__(self, dataframe: pd.DataFrame, lookback: int = 50):
        """
        初始化指标
        
        Args:
            dataframe: 包含 'open', 'high', 'low', 'close', 'volume' 的DataFrame
            lookback: 回溯周期，默认50
        """
        self.dataframe = dataframe.copy()
        self.lookback = lookback
        
        self._dn_rv = None
        self._up_rv = None
        self._dn_signal = None
        self._up_signal = None
        self._upper_channel = None
        self._lower_channel = None
        self._mean_line = None
        
    def calculate(self) -> pd.DataFrame:
        """
        计算所有指标并返回添加了指标列的DataFrame
        
        Returns:
            包含以下新增列的DataFrame:
            - upper_channel: 上轨通道线 (lookback周期最高价)
            - lower_channel: 下轨通道线 (lookback周期最低价)
            - mean_line: 均值线 (EMA)
            - dn_rv: 下跌反转触发价位（双顶确认位）
            - up_rv: 上涨反转触发价位（双底确认位）
            - dn_signal: 双顶确认信号 (bool)
            - up_signal: 双底确认信号 (bool)
        """
        self._calculate_channels()
        self._calculate_mean_line()
        self._calculate_reversal_prices()
        self._calculate_signals()
        
        return self.dataframe
    
    def _calculate_channels(self):
        """计算上下通道线"""
        self.dataframe['upper_channel'] = self.dataframe['high'].rolling(
            window=self.lookback
        ).max()
        self.dataframe['lower_channel'] = self.dataframe['low'].rolling(
            window=self.lookback
        ).min()
        
    def _calculate_mean_line(self):
        """计算均值线 (EMA)"""
        self.dataframe['mean_line'] = self.dataframe['close'].ewm(
            span=self.lookback, adjust=False
        ).mean()
        
    def _calculate_reversal_prices(self):
        """
        计算反转触发价位（完全匹配TradingView逻辑）
        
        逻辑：
        - dn_rv: 在lookback窗口内，最高价出现的那根K线的最低价
        - up_rv: 在lookback窗口内，最低价出现的那根K线的最高价
        
        使用向量化高效实现，与TradingView循环逻辑完全等价
        """
        df = self.dataframe
        lb = self.lookback
        
        rolling_max = df['high'].rolling(window=lb).max()
        rolling_min = df['low'].rolling(window=lb).min()
        
        is_new_high = (df['high'] == rolling_max)
        is_new_low = (df['low'] == rolling_min)
        
        dn_rv_series = pd.Series(index=df.index, dtype=float)
        up_rv_series = pd.Series(index=df.index, dtype=float)
        
        dn_rv_series[is_new_high] = df.loc[is_new_high, 'low']
        up_rv_series[is_new_low] = df.loc[is_new_low, 'high']
        
        self.dataframe['dn_rv'] = dn_rv_series.ffill()
        self.dataframe['up_rv'] = up_rv_series.ffill()
        
        self.dataframe.loc[:lb-1, 'dn_rv'] = np.nan
        self.dataframe.loc[:lb-1, 'up_rv'] = np.nan
        
        self._is_new_high = is_new_high
        self._is_new_low = is_new_low
        
    def _calculate_signals(self):
        """
        计算反转信号（完全匹配TradingView逻辑）
        
        信号逻辑：
        - dn_signal: close < dn_rv 且 当前没有活跃的下跌触发状态
        - up_signal: close > up_rv 且 当前没有活跃的上涨触发状态
        
        触发状态机：信号触发后状态变为True，当前K线出现新极值时重置为False
        """
        df = self.dataframe
        
        dn_signal_list = []
        up_signal_list = []
        
        dn_trigger_active = False
        up_trigger_active = False
        
        for idx in df.index:
            close_val = df.loc[idx, 'close']
            dn_rv_val = df.loc[idx, 'dn_rv']
            up_rv_val = df.loc[idx, 'up_rv']
            
            if self._is_new_high.loc[idx]:
                dn_trigger_active = False
            if self._is_new_low.loc[idx]:
                up_trigger_active = False
            
            dn_signal = False
            up_signal = False
            
            if pd.notna(dn_rv_val) and not dn_trigger_active:
                if close_val < dn_rv_val:
                    dn_signal = True
                    dn_trigger_active = True
                    
            if pd.notna(up_rv_val) and not up_trigger_active:
                if close_val > up_rv_val:
                    up_signal = True
                    up_trigger_active = True
            
            dn_signal_list.append(dn_signal)
            up_signal_list.append(up_signal)
        
        self.dataframe['dn_signal'] = dn_signal_list
        self.dataframe['up_signal'] = up_signal_list
        
    def get_signals(self) -> Tuple[pd.Series, pd.Series]:
        """
        获取信号列
        
        Returns:
            (dn_signal, up_signal) 两个Series
        """
        if 'dn_signal' not in self.dataframe.columns:
            self.calculate()
        return self.dataframe['dn_signal'], self.dataframe['up_signal']
    
    def get_last_signal(self) -> Tuple[bool, bool]:
        """
        获取最后一根K线的信号
        
        Returns:
            (has_dn_signal, has_up_signal)
        """
        if 'dn_signal' not in self.dataframe.columns:
            self.calculate()
        return (
            bool(self.dataframe['dn_signal'].iloc[-1]),
            bool(self.dataframe['up_signal'].iloc[-1])
        )
    
    @staticmethod
    def quick_calc(high: pd.Series, low: pd.Series, close: pd.Series, 
                   lookback: int = 50) -> dict:
        """
        静态方法：快速计算指标
        
        Args:
            high: 最高价序列
            low: 最低价序列
            close: 收盘价序列
            lookback: 回溯周期
            
        Returns:
            包含所有指标的字典
        """
        df = pd.DataFrame({
            'high': high,
            'low': low,
            'close': close
        })
        
        dtb = DoubleTopBottom(df, lookback)
        result_df = dtb.calculate()
        
        return {
            'upper_channel': result_df['upper_channel'],
            'lower_channel': result_df['lower_channel'],
            'mean_line': result_df['mean_line'],
            'dn_rv': result_df['dn_rv'],
            'up_rv': result_df['up_rv'],
            'dn_signal': result_df['dn_signal'],
            'up_signal': result_df['up_signal']
        }
