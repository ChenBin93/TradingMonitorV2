#!/bin/bash
# TradingMonitor V2 — 15M 日内系统启动脚本
cd /root/workspace/project/TradingMonitor/v2

# 只杀 15M profile, 不影响 1H 监控
for pid in $(ps aux | grep "python3 main.py --profile 15m" | grep -v grep | awk '{print $2}'); do
    kill -9 $pid 2>/dev/null
done
sleep 2

setsid nohup python3 main.py --profile 15m > /tmp/v2_15m.log 2>&1 < /dev/null &
PID=$!

echo "V2 15M started (PID: $PID)"
echo "Log: logs/main_15m.log"
echo "Health: localhost:8081/health"
echo "Kill: kill $PID"
