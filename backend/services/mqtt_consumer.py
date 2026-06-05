import asyncio
import json
import logging
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


class MQTTConsumer:
    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        topic: str = "wafer/aoi/defects/#",
        queue_maxsize: int = 100000,
        worker_count: int = 8,
        batch_size: int = 500,
        batch_flush_interval: float = 2.0,
    ):
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.topic = topic
        self.queue_maxsize = queue_maxsize
        self.worker_count = worker_count
        self.batch_size = batch_size
        self.batch_flush_interval = batch_flush_interval

        self._message_queue: Optional[asyncio.Queue] = None
        self._workers: list[asyncio.Task] = []
        self._running = False
        self._mqtt_client = None
        self._dropped_count = 0
        self._processed_count = 0
        self._batch_buffer: list[dict] = []
        self._last_flush = datetime.utcnow()

    async def start(self):
        self._message_queue = asyncio.Queue(maxsize=self.queue_maxsize)
        self._running = True

        for i in range(self.worker_count):
            task = asyncio.create_task(self._consumer_worker(i))
            self._workers.append(task)

        asyncio.create_task(self._batch_flush_loop())

        self._mqtt_client = await self._create_async_client()

        logger.info(
            f"MQTT Consumer started: {self.worker_count} workers, "
            f"queue size {self.queue_maxsize}, batch {self.batch_size}"
        )

    async def stop(self):
        self._running = False
        for task in self._workers:
            task.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

        if self._batch_buffer:
            await self._flush_batch()

        if self._mqtt_client:
            self._mqtt_client.disconnect()
            self._mqtt_client = None

        logger.info(
            f"MQTT Consumer stopped. Processed: {self._processed_count}, "
            f"Dropped: {self._dropped_count}"
        )

    async def _create_async_client(self):
        try:
            import paho.mqtt.client as mqtt

            client = mqtt.Client(
                client_id="wafer-defect-consumer",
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
            logger.warning("paho-mqtt not installed, MQTT consumer disabled")
            return None
        except Exception as e:
            logger.error(f"MQTT connection failed: {e}")
            return None

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            client.subscribe(self.topic, qos=1)
            logger.info(f"MQTT connected, subscribed to {self.topic}")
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
                    logger.warning(
                        f"Queue full, dropped {self._dropped_count} messages total"
                    )
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.warning(f"Invalid MQTT message: {e}")

    def _on_disconnect(self, client, userdata, rc):
        if rc != 0:
            logger.warning(f"MQTT unexpected disconnect (rc={rc}), will auto-reconnect")

    async def _consumer_worker(self, worker_id: int):
        logger.info(f"Worker {worker_id} started")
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
                logger.error(f"Worker {worker_id} error: {e}")
        logger.info(f"Worker {worker_id} stopped")

    async def _process_message(self, message: dict):
        defect = self._parse_defect(message)
        if not defect:
            return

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

            import uuid
            return {
                "defect_id": f"DEF-{uuid.uuid4().hex[:8].upper()}",
                "wafer_id": wafer_id,
                "step_id": step_id,
                "defect_type": defect_type,
                "x": float(x),
                "y": float(y),
                "severity": float(message.get("severity", 1.0)),
                "timestamp": datetime.utcnow(),
            }
        except (ValueError, TypeError) as e:
            logger.warning(f"Failed to parse defect message: {e}")
            return None

    async def _flush_batch(self):
        if not self._batch_buffer:
            return

        batch = self._batch_buffer[:]
        self._batch_buffer.clear()
        self._last_flush = datetime.utcnow()

        try:
            from services.data_store import DataStore
            await DataStore.insert_defects(batch)
            logger.info(f"Flushed batch of {len(batch)} defects to DB")
        except Exception as e:
            logger.error(f"Batch flush failed ({len(batch)} defects): {e}")
            self._batch_buffer.extend(batch)

    async def _batch_flush_loop(self):
        while self._running:
            await asyncio.sleep(self.batch_flush_interval)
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


mqtt_consumer = MQTTConsumer()
