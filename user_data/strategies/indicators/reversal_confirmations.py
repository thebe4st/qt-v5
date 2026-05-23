# indicators/reversal_confirmations.py
"""
Reversal Confirmations Indicator - QuantVue
反转确认指标工具类

使用方法:
    from indicators.reversal_confirmations import ReversalConfirmation
    
    # 在 populate_indicators 中
    rv = ReversalConfirmation(dataframe, lookback=50)
    dataframe = rv.calculate()
    
    # 然后使用生成的列:
    # - dataframe['dn_rv']      下跌反转触发价
    # - dataframe['up_rv']      上涨反转触发价  
    # - dataframe['dn_signal']  下跌反转信号
    # - dataframe['up_signal']  上涨反转信号
    # - dataframe['upper_channel'] 上轨
    # - dataframe['lower_channel'] 下轨
    # - dataframe['mean_line']  均值线(EMA)
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple


class ReversalConfirmation:
    """
    反转确认指标
    
    核心逻辑：
    - dnRv: 在lookback周期内，最高价对应的最低价（突破此价位触发下跌反转）
    - upRv: 在lookback周期内，最低价对应的最高价（突破此价位触发上涨反转）
    - 信号触发后，直到出现新的极值才会重置，防止重复触发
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
        
        # 结果列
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
            - dn_rv: 下跌反转触发价位
            - up_rv: 上涨反转触发价位
            - dn_signal: 下跌反转信号 (bool)
            - up_signal: 上涨反转信号 (bool)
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
        计算反转触发价位
        
        逻辑：
        - dn_rv: 在lookback窗口内，最高价出现的那根K线的最低价
        - up_rv: 在lookback窗口内，最低价出现的那根K线的最高价
        
        使用向量化高效实现
        """
        df = self.dataframe
        lb = self.lookback
        
        # 计算滚动极值
        rolling_max = df['high'].rolling(window=lb).max()
        rolling_min = df['low'].rolling(window=lb).min()
        
        # 标记是否为窗口内的新高/新低
        is_new_high = (df['high'] == rolling_max)
        is_new_low = (df['low'] == rolling_min)
        
        # 方法1: 使用ffill传播最新的极值对应的反向价格
        # 当出现新高时，记录当前的low作为dn_rv，并前向填充直到下一个新高
        dn_rv_series = pd.Series(index=df.index, dtype=float)
        up_rv_series = pd.Series(index=df.index, dtype=float)
        
        # 填充极值点的反向价格
        dn_rv_series[is_new_high] = df.loc[is_new_high, 'low']
        up_rv_series[is_new_low] = df.loc[is_new_low, 'high']
        
        # 前向填充
        self.dataframe['dn_rv'] = dn_rv_series.ffill()
        self.dataframe['up_rv'] = up_rv_series.ffill()
        
        # 处理前lb行（数据不足）
        self.dataframe.loc[:lb-1, 'dn_rv'] = np.nan
        self.dataframe.loc[:lb-1, 'up_rv'] = np.nan
        
        # 保存临时列供信号计算使用
        self._is_new_high = is_new_high
        self._is_new_low = is_new_low
        
    def _calculate_signals(self):
        """
        计算反转信号
        
        信号逻辑：
        - dn_signal: close < dn_rv 且 当前没有活跃的下跌触发状态
        - up_signal: close > up_rv 且 当前没有活跃的上涨触发状态
        
        触发状态机：信号触发后状态变为True，直到出现新的极值才重置为False
        """
        df = self.dataframe
        lb = self.lookback
        
        dn_signal_list = []
        up_signal_list = []
        
        dn_trigger_active = False
        up_trigger_active = False
        
        for idx in df.index:
            # 检查是否需要重置trigger（前一根K线是否出现新高/新低）
            if idx > 0:
                if self._is_new_high.iloc[idx - 1]:
                    dn_trigger_active = False
                if self._is_new_low.iloc[idx - 1]:
                    up_trigger_active = False
            
            close_val = df.loc[idx, 'close']
            dn_rv_val = df.loc[idx, 'dn_rv']
            up_rv_val = df.loc[idx, 'up_rv']
            
            # 判断信号（需要有效价位且trigger未激活）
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
        获取最新的信号列
        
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
        静态方法：快速计算指标，适用于单独使用
        
        Args:
            high: 最高价序列
            low: 最低价序列
            close: 收盘价序列
            lookback: 回溯周期
            
        Returns:
            包含所有指标的字典
        """
        # 创建临时DataFrame
        df = pd.DataFrame({
            'high': high,
            'low': low,
            'close': close
        })
        
        rv = ReversalConfirmation(df, lookback)
        result_df = rv.calculate()
        
        return {
            'upper_channel': result_df['upper_channel'],
            'lower_channel': result_df['lower_channel'],
            'mean_line': result_df['mean_line'],
            'dn_rv': result_df['dn_rv'],
            'up_rv': result_df['up_rv'],
            'dn_signal': result_df['dn_signal'],
            'up_signal': result_df['up_signal']
        }


class ReversalConfirmationSignals:
    """
    轻量级版本：只计算信号，性能更优
    适用于只需要信号而不需要通道线的场景
    """
    
    def __init__(self, dataframe: pd.DataFrame, lookback: int = 50):
        self.dataframe = dataframe
        self.lookback = lookback
        
    def calculate(self) -> pd.DataFrame:
        """仅计算反转信号，不计算通道线"""
        df = self.dataframe
        lb = self.lookback
        
        # 计算滚动极值
        rolling_max = df['high'].rolling(window=lb).max()
        rolling_min = df['low'].rolling(window=lb).min()
        
        is_new_high = (df['high'] == rolling_max)
        is_new_low = (df['low'] == rolling_min)
        
        # 计算dn_rv和up_rv
        dn_rv = pd.Series(index=df.index, dtype=float)
        up_rv = pd.Series(index=df.index, dtype=float)
        
        dn_rv[is_new_high] = df.loc[is_new_high, 'low']
        up_rv[is_new_low] = df.loc[is_new_low, 'high']
        
        dn_rv = dn_rv.ffill()
        up_rv = up_rv.ffill()
        
        dn_rv[:lb-1] = np.nan
        up_rv[:lb-1] = np.nan
        
        # 计算信号
        dn_signal = []
        up_signal = []
        dn_active = False
        up_active = False
        
        for i in range(len(df)):
            if i > 0:
                if is_new_high.iloc[i-1]:
                    dn_active = False
                if is_new_low.iloc[i-1]:
                    up_active = False
            
            dn_sig = False
            up_sig = False
            
            if pd.notna(dn_rv.iloc[i]) and not dn_active:
                if df['close'].iloc[i] < dn_rv.iloc[i]:
                    dn_sig = True
                    dn_active = True
                    
            if pd.notna(up_rv.iloc[i]) and not up_active:
                if df['close'].iloc[i] > up_rv.iloc[i]:
                    up_sig = True
                    up_active = True
            
            dn_signal.append(dn_sig)
            up_signal.append(up_sig)
        
        self.dataframe['dn_signal'] = dn_signal
        self.dataframe['up_signal'] = up_signal
        
        return self.dataframe