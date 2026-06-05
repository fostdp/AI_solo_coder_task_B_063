from services.data_store import DataStore
from models import AlertLevel
import uuid
from datetime import datetime


class AlertService:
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
        await self._notify_wechat(message, level=1)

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
        await self._notify_wechat(message, level=2)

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

    async def _notify_wechat(self, message: str, level: int):
        print(f"[WeChat Notify] Level {level}: {message}")
