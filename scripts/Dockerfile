FROM python:3.12-slim

WORKDIR /app

COPY scripts/aoi_simulator.py .

RUN pip install --no-cache-dir aiohttp paho-mqtt pyyaml

ENV API_BASE=http://fastapi:8000/api
ENV MQTT_BROKER=mqtt-broker
ENV MQTT_PORT=1883
ENV WAFER_COUNT=100000
ENV STEP_COUNT=200
ENV AOI_PER_STEP=3
ENV BATCH_SIZE=500
ENV INTERVAL_SECONDS=86400

CMD ["python", "aoi_simulator.py"]
