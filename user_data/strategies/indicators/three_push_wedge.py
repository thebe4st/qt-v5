# indicators/three_push_wedge.py
"""
Three Push Wedge Pattern Indicator - QuantVue
三推契型形态识别指标

三推契型是一种趋势反转形态，特征：
- 包含三个推动浪（push）
- 价格通道逐渐收敛
- 通常出现在趋势末端，预示反转

使用方法:
    from indicators.three_push_wedge import ThreePushWedge
    
    tpw = ThreePushWedge(dataframe, lookback=30, min_pushes=3)
    dataframe = tpw.calculate()
    
    # 使用生成的列:
    # - wedge_type: 契型类型 ('bullish', 'bearish', None)
    # - wedge_start: 契型起始索引
    # - wedge_end: 契型结束索引  
    # - wedge_signal: 契型确认信号 (bool)
    # - push_count: 当前推动浪计数
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple, Dict, Any


class ThreePushWedge:
    """
    三推契型形态识别指标
    
    核心逻辑：
    - 上升契型(Bullish Wedge): 高点和低点依次抬高，但高点抬高幅度小于低点
    - 下降契型(Bearish Wedge): 低点和高点依次降低，但低点降低幅度小于高点
    - 识别三个推动浪结构
    - 突破/跌破趋势线时触发信号
    """
    
    def __init__(self, dataframe: pd.DataFrame, lookback: int = 30, 
                 min_pushes: int = 3, threshold: float = 0.3):
        """
        初始化指标
        
        Args:
            dataframe: 包含 'open', 'high', 'low', 'close' 的DataFrame
            lookback: 回溯周期，默认30
            min_pushes: 最小推动浪数量，默认3
            threshold: 收敛阈值，判断是否为契型的收敛程度，默认0.3
        """
        self.dataframe = dataframe.copy()
        self.lookback = lookback
        self.min_pushes = min_pushes
        self.threshold = threshold
        
        self._wedge_type = None
        self._wedge_start = None
        self._wedge_end = None
        self._push_count = None
        
    def calculate(self) -> pd.DataFrame:
        """
        计算所有指标
        
        Returns:
            包含契型识别结果的DataFrame
        """
        self._find_pushes()
        self._identify_wedge()
        self._calculate_signals()
        
        return self.dataframe
    
    def _find_pushes(self):
        """识别推动浪"""
        df = self.dataframe
        lb = self.lookback
        
        df['push_high'] = df['high'].rolling(window=lb).max()
        df['push_low'] = df['low'].rolling(window=lb).min()
        
        df['is_new_high'] = (df['high'] == df['push_high'])
        df['is_new_low'] = (df['low'] == df['push_low'])
        
        df['push_count'] = 0
        count = 0
        
        for i in range(len(df)):
            if df['is_new_high'].iloc[i] or df['is_new_low'].iloc[i]:
                count += 1
            df.loc[df.index[i], 'push_count'] = count
        
    def _identify_wedge(self):
        """识别契型形态"""
        df = self.dataframe
        lb = self.lookback
        min_pushes = self.min_pushes
        
        wedge_type = [None] * len(df)
        wedge_start = [np.nan] * len(df)
        wedge_end = [np.nan] * len(df)
        
        for i in range(lb, len(df)):
            window = df.iloc[i-lb+1:i+1]
            
            highs = window['high'].values
            lows = window['low'].values
            
            high_trend = self._calculate_trend(highs)
            low_trend = self._calculate_trend(lows)
            
            if high_trend is not None and low_trend is not None:
                if high_trend > 0 and low_trend > 0:
                    high_slope = self._calculate_slope(highs)
                    low_slope = self._calculate_slope(lows)
                    
                    if high_slope > 0 and low_slope > 0 and high_slope < low_slope:
                        convergence_ratio = high_slope / low_slope
                        if convergence_ratio < self.threshold:
                            wedge_type[i] = 'bullish'
                            wedge_start[i] = window.index[0]
                            wedge_end[i] = window.index[-1]
                            
                elif high_trend < 0 and low_trend < 0:
                    high_slope = self._calculate_slope(highs)
                    low_slope = self._calculate_slope(lows)
                    
                    if high_slope < 0 and low_slope < 0 and abs(high_slope) > abs(low_slope):
                        convergence_ratio = abs(low_slope) / abs(high_slope)
                        if convergence_ratio < self.threshold:
                            wedge_type[i] = 'bearish'
                            wedge_start[i] = window.index[0]
                            wedge_end[i] = window.index[-1]
        
        df['wedge_type'] = wedge_type
        df['wedge_start'] = wedge_start
        df['wedge_end'] = wedge_end
        
    def _calculate_trend(self, prices: np.ndarray) -> Optional[int]:
        """计算价格趋势方向"""
        if len(prices) < 3:
            return None
            
        diffs = np.diff(prices)
        positive_count = np.sum(diffs > 0)
        negative_count = np.sum(diffs < 0)
        
        if positive_count > len(diffs) * 0.6:
            return 1
        elif negative_count > len(diffs) * 0.6:
            return -1
        else:
            return None
    
    def _calculate_slope(self, prices: np.ndarray) -> float:
        """计算价格斜率"""
        x = np.arange(len(prices))
        y = prices
        
        if len(x) < 2:
            return 0.0
            
        n = len(x)
        slope = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / \
                (n * np.sum(x * x) - np.sum(x) ** 2)
        
        return slope
    
    def _calculate_signals(self):
        """计算契型突破信号"""
        df = self.dataframe
        
        df['wedge_signal'] = False
        df['wedge_direction'] = None
        
        for i in range(1, len(df)):
            prev_type = df['wedge_type'].iloc[i-1]
            curr_type = df['wedge_type'].iloc[i]
            
            if prev_type is not None and curr_type is None:
                if prev_type == 'bullish':
                    if df['close'].iloc[i] > df['high'].iloc[i-1]:
                        df.loc[df.index[i], 'wedge_signal'] = True
                        df.loc[df.index[i], 'wedge_direction'] = 'long'
                        
                elif prev_type == 'bearish':
                    if df['close'].iloc[i] < df['low'].iloc[i-1]:
                        df.loc[df.index[i], 'wedge_signal'] = True
                        df.loc[df.index[i], 'wedge_direction'] = 'short'
    
    def get_wedge_signals(self) -> pd.Series:
        """获取契型信号"""
        if 'wedge_signal' not in self.dataframe.columns:
            self.calculate()
        return self.dataframe['wedge_signal']
    
    def get_last_wedge(self) -> Dict[str, Any]:
        """获取最后一个识别到的契型信息"""
        if 'wedge_type' not in self.dataframe.columns:
            self.calculate()
            
        df = self.dataframe
        last_wedge = df[df['wedge_type'].notna()].iloc[-1:]
        
        if len(last_wedge) == 0:
            return {
                'type': None,
                'start': None,
                'end': None,
                'signal': False,
                'direction': None
            }
            
        return {
            'type': last_wedge['wedge_type'].iloc[0],
            'start': last_wedge['wedge_start'].iloc[0],
            'end': last_wedge['wedge_end'].iloc[0],
            'signal': bool(df['wedge_signal'].iloc[-1]),
            'direction': df['wedge_direction'].iloc[-1]
        }
    
    @staticmethod
    def quick_calc(high: pd.Series, low: pd.Series, close: pd.Series,
                   lookback: int = 30, min_pushes: int = 3, 
                   threshold: float = 0.3) -> dict:
        """
        静态方法：快速计算指标
        
        Args:
            high: 最高价序列
            low: 最低价序列
            close: 收盘价序列
            lookback: 回溯周期
            min_pushes: 最小推动浪数量
            threshold: 收敛阈值
            
        Returns:
            包含所有指标的字典
        """
        df = pd.DataFrame({
            'high': high,
            'low': low,
            'close': close
        })
        
        tpw = ThreePushWedge(df, lookback, min_pushes, threshold)
        result_df = tpw.calculate()
        
        return {
            'wedge_type': result_df['wedge_type'],
            'wedge_start': result_df['wedge_start'],
            'wedge_end': result_df['wedge_end'],
            'wedge_signal': result_df['wedge_signal'],
            'wedge_direction': result_df['wedge_direction'],
            'push_count': result_df['push_count']
        }
