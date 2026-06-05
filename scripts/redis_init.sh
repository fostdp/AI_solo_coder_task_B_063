#!/usr/bin/env bash
set -e

REDIS_HOST="${REDIS_HOST:-localhost}"
REDIS_PORT="${REDIS_PORT:-6379}"
CONSUMER_GROUP="${CONSUMER_GROUP:-wafer-system}"

STREAMS=(
  "wafer.defects.raw"
  "wafer.yield.predicted"
  "wafer.root_cause.analyzed"
)

echo "Configuring Redis Stream consumer groups..."

for stream in "${STREAMS[@]}"; do
  echo "Creating consumer group '${CONSUMER_GROUP}' for stream '${stream}'..."
  redis-cli -h "${REDIS_HOST}" -p "${REDIS_PORT}" \
    XGROUP CREATE "${stream}" "${CONSUMER_GROUP}" 0 MKSTREAM 2>/dev/null \
    || echo "  Group already exists, skipping."
done

echo "Setting stream maxlen trimming..."
for stream in "${STREAMS[@]}"; do
  redis-cli -h "${REDIS_HOST}" -p "${REDIS_PORT}" \
    XTRIM "${stream}" MAXLEN ~ 100000
done

echo "Redis Stream configuration complete."
echo "Consumer group: ${CONSUMER_GROUP}"
echo "Streams: ${STREAMS[*]}"
