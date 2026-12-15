#!/bin/bash
# TradingMonitor V2 — 1H 主周期启动脚本 (不杀 15M profile)
cd /root/workspace/project/TradingMonitor/v2

for pid in $(ps aux | grep "python3 main.py" | grep -v "profile 15m" | grep -v grep | awk '{print $2}'); do
    kill -9 $pid 2>/dev/null
done
sleep 2

setsid nohup python3 main.py --profile 1h > /tmp/v2.log 2>&1 < /dev/null &
PID=$!

echo "V2 1H started (PID: $PID)"
echo "Log: logs/main.log"
echo "Health: localhost:8080/health"
echo "Kill: kill $PID"
