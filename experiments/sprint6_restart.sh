#!/bin/sh
# Stop the model server of the running system, and measure how long the customers notice it. Start the system first: sh deploy/start.sh
cd "$(dirname "$0")/.." || exit 1
now() { date +%s.%N; }
start=$(now)
systemctl --user kill --signal=SIGKILL support-models
sleep 0.5
until curl -sf -o /dev/null http://127.0.0.1:8080/health; do sleep 0.2; done
ready=$(now)
curl -s -o /dev/null http://127.0.0.1:8080/answer -H 'content-type: application/json' -d '{"question": "How do I change the logo in my invoices?"}'
echo "$start $ready $(now)" | awk '{printf "{\"ready\": %.1f, \"first\": %.1f}\n", $2 - $1, $3 - $2}' | tee results/sprint6/restart.json
