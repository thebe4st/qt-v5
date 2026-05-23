### 下载数据

```bash
freqtrade download-data --exchange okx --trading-mode futures --candle-types futures --pairs BTC/USDT:USDT ETH/USDT:USDT -t 5m --days 180
```

### 回测

```bash
freqtrade backtesting --strategy ReversalStrategy --config user_data/config.json --pairs BTC/USDT:USDT ETH/USDT:USDT --timeframe 5m
```