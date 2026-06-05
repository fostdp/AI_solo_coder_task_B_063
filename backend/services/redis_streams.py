import asyncio
import json
import logging
from typing import Callable, Optional

from services.config_loader import get_redis_config, get_stream_config

logger = logging.getLogger(__name__)


class StreamBus:
    def __init__(self):
        self._redis = None
        self._connected = False
        self._consumers: dict[str, list[Callable]] = {}
        self._consumer_tasks: list[asyncio.Task] = []
        self._running = False
        redis_cfg = get_redis_config()
        self._url = redis_cfg.get("url", "redis://localhost:6379")
        self._max_len = redis_cfg.get("stream_max_len", 100000)
        self._group = redis_cfg.get("consumer_group", "wafer-system")
        self._consumer_names = redis_cfg.get("consumer_names", {})
        self._streams = get_stream_config()

    async def connect(self) -> bool:
        try:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url(self._url, decode_responses=True)
            await self._redis.ping()
            self._connected = True
            logger.info(f"StreamBus connected to Redis at {self._url}")
            await self._ensure_groups()
            return True
        except ImportError:
            logger.warning("redis.asyncio not available, StreamBus using in-process fallback")
            self._connected = False
            return False
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}, using in-process fallback")
            self._connected = False
            return False

    async def _ensure_groups(self):
        if not self._connected:
            return
        for stream_key in self._streams.values():
            try:
                await self._redis.xgroup_create(stream_key, self._group, id="0", mkstream=True)
            except Exception:
                pass

    async def disconnect(self):
        self._running = False
        for task in self._consumer_tasks:
            task.cancel()
        await asyncio.gather(*self._consumer_tasks, return_exceptions=True)
        self._consumer_tasks.clear()
        if self._redis:
            await self._redis.close()
            self._redis = None
        self._connected = False
        logger.info("StreamBus disconnected")

    @property
    def is_connected(self) -> bool:
        return self._connected

    def stream_name(self, logical_name: str) -> str:
        return self._streams.get(logical_name, logical_name)

    async def publish(self, stream_logical: str, data: dict):
        stream_key = self.stream_name(stream_logical)
        payload = {k: json.dumps(v) if isinstance(v, (dict, list)) else str(v) for k, v in data.items() if v is not None}

        if self._connected:
            try:
                await self._redis.xadd(stream_key, payload, maxlen=self._max_len, approximate=True)
                return
            except Exception as e:
                logger.warning(f"Redis XADD failed for {stream_key}: {e}, falling back to in-process")

        await self._invoke_callbacks(stream_logical, data)

    def subscribe(self, stream_logical: str, callback: Callable):
        if stream_logical not in self._consumers:
            self._consumers[stream_logical] = []
        self._consumers[stream_logical].append(callback)

    async def start_consumers(self):
        if not self._connected:
            logger.info("StreamBus: Redis not connected, consumer loops skipped (in-process fallback active)")
            return
        self._running = True
        for stream_logical, stream_key in self._streams.items():
            if stream_logical not in self._consumers or not self._consumers[stream_logical]:
                continue
            consumer_name = self._consumer_names.get(stream_logical, f"consumer-{stream_logical}")
            task = asyncio.create_task(
                self._consumer_loop(stream_logical, stream_key, consumer_name)
            )
            self._consumer_tasks.append(task)
        logger.info(f"StreamBus: started {len(self._consumer_tasks)} Redis Stream consumer loops")

    async def _consumer_loop(self, stream_logical: str, stream_key: str, consumer_name: str):
        logger.info(f"StreamBus consumer started: {stream_key} as {consumer_name}")
        while self._running:
            try:
                results = await self._redis.xreadgroup(
                    self._group, consumer_name, {stream_key: ">"},
                    count=10, block=2000
                )
                if results:
                    for stream_name_val, messages in results:
                        for msg_id, fields in messages:
                            data = {}
                            for k, v in fields.items():
                                try:
                                    data[k] = json.loads(v)
                                except (json.JSONDecodeError, TypeError):
                                    data[k] = v
                            await self._invoke_callbacks(stream_logical, data)
                            await self._redis.xack(stream_name_val, self._group, msg_id)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"StreamBus consumer error on {stream_key}: {e}")
                await asyncio.sleep(1)

    async def _invoke_callbacks(self, stream_logical: str, data: dict):
        callbacks = self._consumers.get(stream_logical, [])
        for cb in callbacks:
            try:
                result = cb(data)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.error(f"StreamBus callback error on {stream_logical}: {e}")


stream_bus = StreamBus()
