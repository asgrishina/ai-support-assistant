#!/bin/bash
# Stop one part of the running system at a time, and record what a customer sees.
# Start the complete system first (see README). Usage: bash experiments/sprint4_failures.sh
cd "$(dirname "$0")/.." || exit 1
OUT=results/sprint4/failures.jsonl
URL=http://127.0.0.1:8080

ask() { # CASE STEP PATH BODY: send one request and save the reply
  curl -s -m 90 -w '\n%{http_code} %{time_total}' "$URL/$3" -H 'content-type: application/json' ${4:+-d "$4"} |
    python3 -c '
import json, sys
*body, last = sys.stdin.read().split("\n")
status, seconds = last.split()
try: reply = json.loads("\n".join(body))
except ValueError: reply = {}
row = {"case": sys.argv[1], "step": sys.argv[2], "status": int(status), "seconds": float(seconds),
       "text": reply.get("text") or reply.get("detail") or reply, "stop_reason": reply.get("stop_reason")}
print(json.dumps(row))' "$1" "$2" | tee -a $OUT
}
wait_ready() { # print the seconds until the service is ready again
  local start=$SECONDS
  until [ "$(curl -s -o /dev/null -w '%{http_code}' $URL/health)" = 200 ]; do sleep 0.5; done
  echo "{\"case\": \"$1\", \"step\": \"ready again\", \"seconds\": $((SECONDS - start))}" | tee -a $OUT
}
QUESTION='{"question": "How do I change the logo in my invoices?"}'
TICKET='{"summary": "TEST ticket of the failure test"}'

ask database before answer "$QUESTION"
docker compose stop -t 2 qdrant 2>/dev/null
ask database during answer "$QUESTION"
ask database health health
docker compose start qdrant 2>/dev/null
wait_ready database

kill "$(fuser 11500/tcp 2>/dev/null | awk '{print $1}')"
sleep 1
ask models during answer "$QUESTION"
ask models ticket tickets "$TICKET"
ask models health health
start=$SECONDS # the alert needs one minute, and the health check runs every 30 s
until curl -sG http://127.0.0.1:9091/api/v1/query --data-urlencode 'query=ALERTS{alertname="AssistantNotReady",alertstate="firing"}' |
  grep -q AssistantNotReady || [ $((SECONDS - start)) -gt 180 ]; do sleep 1; done
echo "{\"case\": \"models\", \"step\": \"alert\", \"seconds\": $((SECONDS - start))}" | tee -a $OUT
bash deploy/models.sh > /dev/null 2>&1 &
wait_ready models
ask models after answer "$QUESTION"

docker compose exec -T app python -c "import os, signal; os.kill(1, signal.SIGTERM)"
sleep 0.3
wait_ready service
ask service after answer "$QUESTION"
echo "The model server runs in the background now: process $(fuser 11500/tcp 2>/dev/null)"
