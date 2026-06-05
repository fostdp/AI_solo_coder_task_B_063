import asyncio
import uuid
import logging
from datetime import datetime
from collections import defaultdict

from services.config_loader import get_alarm_config
from services.data_store import DataStore
from models import AlertLevel
from services.redis_streams import stream_bus

logger = logging.getLogger(__name__)


class AlarmAggregator:
    def __init__(self):
        alarm_cfg = get_alarm_config()
        self._aggregate_interval = alarm_cfg.get("wechat_aggregate_interval_seconds", 300)
        self._max_per_push = alarm_cfg.get("max_messages_per_push", 20)

        self._buffer: dict[int, list[str]] = defaultdict(list)
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._running = False

    async def start(self):
        self._running = True
        self._task = asyncio.create_task(self._aggregate_loop())

        stream_bus.subscribe("yield_predictions", self._on_yield_event)
        stream_bus.subscribe("root_cause_results", self._on_root_cause_event)

        logger.info(f"AlarmAggregator started (interval={self._aggregate_interval}s)")

    async def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        async with self._lock:
            for level, messages in self._buffer.items():
                if messages:
                    await self._do_push(level, messages)
            self._buffer.clear()

    async def _on_yield_event(self, data: dict):
        try:
            wafer_id = data.get("wafer_id", "")
            predicted_yield = float(data.get("predicted_yield", "100"))
            is_risk = data.get("is_risk", "False") == "True"
            batch_id = data.get("batch_id", "")

            if predicted_yield < 85.0:
                await self.create_batch_alert(wafer_id, batch_id, predicted_yield)
        except Exception as e:
            logger.error(f"AlarmAggregator yield event error: {e}")

    async def _on_root_cause_event(self, data: dict):
        try:
            step_id = data.get("step_id", "")
            confidence = float(data.get("confidence", "0"))
            root_equipment = data.get("root_equipment", "")

            if confidence > 0.85 and root_equipment:
                message = (
                    f"根因分析高置信告警: 工序 {step_id} "
                    f"根因设备 {root_equipment} (置信度 {confidence:.0%})"
                )
                await self.enqueue(message, level=1)
        except Exception as e:
            logger.error(f"AlarmAggregator root_cause event error: {e}")

    async def enqueue(self, message: str, level: int):
        async with self._lock:
            self._buffer[level].append(message)

    async def create_process_alert(
        self, step_id: str, defect_rate: float, baseline: float, sigma: float
    ):
        alert_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
        message = (
            f"一级工序告警: 工序 {step_id} 缺陷率 {defect_rate:.4f} "
            f"超过基线 {baseline:.4f} 的 3σ ({baseline + 3*sigma:.4f})"
        )

        doc = {
            "alert_id": alert_id,
            "level": AlertLevel.PROCESS_ALERT.value,
            "message": message,
            "step_id": step_id,
            "status": "active",
            "timestamp": datetime.utcnow(),
            "details": {
                "defect_rate": defect_rate,
                "baseline": baseline,
                "sigma": sigma,
                "threshold": baseline + 3 * sigma,
            },
        }

        await DataStore.insert_alert(doc)
        await self.enqueue(message, level=1)
        return doc

    async def create_batch_alert(
        self, wafer_id: str, batch_id: str, predicted_yield: float
    ):
        alert_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
        message = (
            f"二级批次告警: 晶圆 {wafer_id} (批次 {batch_id}) "
            f"预测良率 {predicted_yield:.1f}% 低于85%阈值"
        )

        doc = {
            "alert_id": alert_id,
            "level": AlertLevel.BATCH_ALERT.value,
            "message": message,
            "wafer_id": wafer_id,
            "batch_id": batch_id,
            "status": "active",
            "timestamp": datetime.utcnow(),
            "details": {
                "predicted_yield": predicted_yield,
                "threshold": 85.0,
            },
        }

        await DataStore.insert_alert(doc)
        await self.enqueue(message, level=2)
        return doc

    async def check_process_alerts(self, step_id: str):
        step_info = await DataStore.find_one_process_step({"step_id": step_id})
        if not step_info:
            return None

        baseline = step_info.get("baseline_defect_rate", 0.01)

        from datetime import timedelta
        since = datetime.utcnow() - timedelta(hours=24)

        results = await DataStore.aggregate_defects_by_step([
            {"$match": {"step_id": step_id}},
            {"$group": {"_id": "$wafer_id", "count": {"$sum": 1}}},
        ])

        if not results:
            return None

        defect_rates = [r["count"] / 100000 for r in results if "count" in r]
        if not defect_rates:
            return None

        avg_rate = sum(defect_rates) / len(defect_rates)
        sigma = (sum((r - avg_rate) ** 2 for r in defect_rates) / len(defect_rates)) ** 0.5
        threshold = baseline + 3 * sigma

        if avg_rate > threshold:
            return await self.create_process_alert(step_id, avg_rate, baseline, sigma)

        return None

    async def _aggregate_loop(self):
        while self._running:
            await asyncio.sleep(self._aggregate_interval)
            await self._flush_all()

    async def _flush_all(self):
        async with self._lock:
            for level, messages in self._buffer.items():
                if not messages:
                    continue
                batch = messages[:]
                self._buffer[level] = []
                await self._do_push(level, batch)

    async def _do_push(self, level: int, messages: list[str]):
        if not messages:
            return
        for i in range(0, len(messages), self._max_per_push):
            chunk = messages[i:i + self._max_per_push]
            await self._send_to_wechat(level, chunk)

    async def _send_to_wechat(self, level: int, messages: list[str]):
        level_name = "一级工序告警" if level == 1 else "二级批次告警"
        count = len(messages)
        if count == 1:
            body = messages[0]
        else:
            if count <= 5:
                body = f"【{level_name}聚合 x{count}】\n" + "\n".join(
                    f"{idx+1}. {m[:80]}" for idx, m in enumerate(messages)
                )
            else:
                summary = messages[0][:60] + "..."
                body = f"【{level_name}聚合 x{count}】\n{summary}\n... 共 {count} 条告警"

        logger.info(f"[WeChat Push] Level {level}: {body[:120]}")

        try:
            notification = {
                "channel": "wechat_work",
                "level": level,
                "message": body,
                "aggregated_count": count,
                "timestamp": datetime.utcnow(),
                "status": "sent",
            }
            if DataStore.is_db():
                await DataStore.insert_alert(notification)
        except Exception as e:
            logger.error(f"WeChat push log failed: {e}")


alarm_aggregator = AlarmAggregator()
