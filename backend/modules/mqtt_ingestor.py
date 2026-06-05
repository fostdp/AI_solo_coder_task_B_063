import asyncio
import json
import logging
import uuid
from datetime import datetime
from typing import Optional

from services.config_loader import get_mqtt_config
from services.data_store import DataStore
from services.redis_streams import stream_bus

logger = logging.getLogger(__name__)


class MqttIngestor:
    def __init__(self):
        cfg = get_mqtt_config()
        self.broker_host = cfg.get("broker_host", "localhost")
        self.broker_port = cfg.get("broker_port", 1883)
        self.topic = cfg.get("topic", "wafer/aoi/defects/#")
        self.queue_maxsize = cfg.get("queue_maxsize", 100000)
        self.worker_count = cfg.get("worker_count", 8)
        self.batch_size = cfg.get("batch_size", 500)
        self.batch_flush_interval = cfg.get("batch_flush_interval", 2.0)

        self._message_queue: Optional[asyncio.Queue] = None
        self._workers: list[asyncio.Task] = []
        self._running = False
        self._mqtt_client = None
        self._dropped_count = 0
        self._processed_count = 0
        self._batch_buffer: list[dict] = []
        self._flush_lock = asyncio.Lock()

    async def start(self):
        self._message_queue = asyncio.Queue(maxsize=self.queue_maxsize)
        self._running = True

        for i in range(self.worker_count):
            task = asyncio.create_task(self._consumer_worker(i))
            self._workers.append(task)

        asyncio.create_task(self._batch_flush_loop())

        self._mqtt_client = await self._create_mqtt_client()

        logger.info(
            f"MqttIngestor started: {self.worker_count} workers, "
            f"queue={self.queue_maxsize}, batch={self.batch_size}"
        )

    async def stop(self):
        self._running = False
        for task in self._workers:
            task.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

        async with self._flush_lock:
            if self._batch_buffer:
                await self._flush_batch()

        if self._mqtt_client:
            self._mqtt_client.disconnect()
            self._mqtt_client = None

        logger.info(
            f"MqttIngestor stopped. Processed={self._processed_count}, "
            f"Dropped={self._dropped_count}"
        )

    async def _create_mqtt_client(self):
        try:
            import paho.mqtt.client as mqtt

            client = mqtt.Client(
                client_id="wafer-defect-ingestor",
                clean_session=True,
                protocol=mqtt.MQTTv311,
            )
            client.max_inflight_messages_set(2000)
            client.reconnect_delay_set(min_delay=1, max_delay=30)

            client.on_connect = self._on_connect
            client.on_message = self._on_message_sync
            client.on_disconnect = self._on_disconnect

            client.connect(self.broker_host, self.broker_port, keepalive=60)
            client.loop_start()
            return client
        except ImportError:
            logger.warning("paho-mqtt not installed, MqttIngestor disabled")
            return None
        except Exception as e:
            logger.error(f"MQTT connection failed: {e}")
            return None

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            client.subscribe(self.topic, qos=1)
            logger.info(f"MqttIngestor connected, subscribed to {self.topic}")
        else:
            logger.error(f"MQTT connection failed with code {rc}")

    def _on_message_sync(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            try:
                self._message_queue.put_nowait(payload)
            except asyncio.QueueFull:
                self._dropped_count += 1
                if self._dropped_count % 1000 == 0:
                    logger.warning(f"Queue full, dropped {self._dropped_count} messages total")
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.warning(f"Invalid MQTT message: {e}")

    def _on_disconnect(self, client, userdata, rc):
        if rc != 0:
            logger.warning(f"MQTT unexpected disconnect (rc={rc}), will auto-reconnect")

    async def _consumer_worker(self, worker_id: int):
        logger.info(f"MqttIngestor worker {worker_id} started")
        while self._running:
            try:
                message = await asyncio.wait_for(
                    self._message_queue.get(), timeout=1.0
                )
                await self._process_message(message)
                self._processed_count += 1
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"MqttIngestor worker {worker_id} error: {e}")
        logger.info(f"MqttIngestor worker {worker_id} stopped")

    async def _process_message(self, message: dict):
        defect = self._parse_defect(message)
        if not defect:
            return

        async with self._flush_lock:
            self._batch_buffer.append(defect)
            if len(self._batch_buffer) >= self.batch_size:
                await self._flush_batch()

    def _parse_defect(self, message: dict) -> Optional[dict]:
        try:
            wafer_id = message.get("wafer_id")
            step_id = message.get("step_id")
            defect_type = message.get("defect_type")
            x = message.get("x")
            y = message.get("y")

            if not all([wafer_id, step_id, defect_type, x is not None, y is not None]):
                return None

            defect_id = f"DEF-{uuid.uuid4().hex[:8].upper()}"
            return {
                "defect_id": defect_id,
                "wafer_id": wafer_id,
                "step_id": step_id,
                "defect_type": defect_type,
                "x": float(x),
                "y": float(y),
                "severity": float(message.get("severity", 1.0)),
                "timestamp": datetime.utcnow().isoformat(),
            }
        except (ValueError, TypeError) as e:
            logger.warning(f"Failed to parse defect message: {e}")
            return None

    async def _flush_batch(self):
        if not self._batch_buffer:
            return

        batch = self._batch_buffer[:]
        self._batch_buffer.clear()

        try:
            db_docs = []
            for d in batch:
                doc = dict(d)
                doc["timestamp"] = datetime.utcnow()
                db_docs.append(doc)
            await DataStore.insert_defects(db_docs)
            logger.info(f"MqttIngestor flushed {len(batch)} defects to DB")

            for d in batch:
                try:
                    await stream_bus.publish("defects_raw", {
                        "defect_id": d["defect_id"],
                        "wafer_id": d["wafer_id"],
                        "step_id": d["step_id"],
                        "defect_type": d["defect_type"],
                        "x": str(d["x"]),
                        "y": str(d["y"]),
                        "severity": str(d["severity"]),
                        "timestamp": d["timestamp"],
                    })
                except Exception as e:
                    logger.debug(f"Stream publish failed for defect {d['defect_id']}: {e}")

        except Exception as e:
            logger.error(f"MqttIngestor batch flush failed ({len(batch)} defects): {e}")
            self._batch_buffer.extend(batch)

    async def _batch_flush_loop(self):
        while self._running:
            await asyncio.sleep(self.batch_flush_interval)
            async with self._flush_lock:
                if self._batch_buffer:
                    await self._flush_batch()

    def get_stats(self) -> dict:
        return {
            "processed": self._processed_count,
            "dropped": self._dropped_count,
            "queue_size": self._message_queue.qsize() if self._message_queue else 0,
            "queue_max": self.queue_maxsize,
            "buffer_size": len(self._batch_buffer),
            "workers": len(self._workers),
            "running": self._running,
        }


mqtt_ingestor = MqttIngestor()
