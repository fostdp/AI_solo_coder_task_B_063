import asyncio
import aiohttp
import random
import math
import json
import time
from datetime import datetime, timedelta

API_BASE = "http://localhost:8000/api"

PROCESS_STEPS = [
    {"step_id": "STEP-001", "step_name": "光刻1-关键层", "defect_profile": {"particle": 0.4, "scratch": 0.2, "pattern": 0.4}},
    {"step_id": "STEP-002", "step_name": "光刻2-金属层", "defect_profile": {"particle": 0.3, "scratch": 0.3, "pattern": 0.4}},
    {"step_id": "STEP-003", "step_name": "光刻3-通孔层", "defect_profile": {"particle": 0.5, "scratch": 0.2, "pattern": 0.3}},
    {"step_id": "STEP-004", "step_name": "刻蚀1-栅极", "defect_profile": {"particle": 0.5, "scratch": 0.3, "pattern": 0.2}},
    {"step_id": "STEP-005", "step_name": "刻蚀2-金属", "defect_profile": {"particle": 0.4, "scratch": 0.4, "pattern": 0.2}},
    {"step_id": "STEP-006", "step_name": "刻蚀3-接触孔", "defect_profile": {"particle": 0.6, "scratch": 0.2, "pattern": 0.2}},
    {"step_id": "STEP-007", "step_name": "沉积1-栅氧化", "defect_profile": {"particle": 0.7, "scratch": 0.1, "pattern": 0.2}},
    {"step_id": "STEP-008", "step_name": "沉积2-金属层", "defect_profile": {"particle": 0.6, "scratch": 0.2, "pattern": 0.2}},
    {"step_id": "STEP-009", "step_name": "沉积3-钝化层", "defect_profile": {"particle": 0.5, "scratch": 0.3, "pattern": 0.2}},
    {"step_id": "STEP-010", "step_name": "CMP1-氧化物", "defect_profile": {"particle": 0.3, "scratch": 0.5, "pattern": 0.2}},
    {"step_id": "STEP-011", "step_name": "CMP2-金属铜", "defect_profile": {"particle": 0.2, "scratch": 0.6, "pattern": 0.2}},
    {"step_id": "STEP-012", "step_name": "CMP3-最终抛光", "defect_profile": {"particle": 0.3, "scratch": 0.5, "pattern": 0.2}},
    {"step_id": "STEP-013", "step_name": "离子注入1", "defect_profile": {"particle": 0.5, "scratch": 0.2, "pattern": 0.3}},
    {"step_id": "STEP-014", "step_name": "离子注入2", "defect_profile": {"particle": 0.4, "scratch": 0.3, "pattern": 0.3}},
    {"step_id": "STEP-015", "step_name": "退火1", "defect_profile": {"particle": 0.6, "scratch": 0.2, "pattern": 0.2}},
    {"step_id": "STEP-016", "step_name": "清洗1-预光刻", "defect_profile": {"particle": 0.8, "scratch": 0.1, "pattern": 0.1}},
    {"step_id": "STEP-017", "step_name": "清洗2-后刻蚀", "defect_profile": {"particle": 0.7, "scratch": 0.2, "pattern": 0.1}},
    {"step_id": "STEP-018", "step_name": "清洗3-最终", "defect_profile": {"particle": 0.8, "scratch": 0.1, "pattern": 0.1}},
    {"step_id": "STEP-019", "step_name": "检测1-AOI", "defect_profile": {"particle": 0.3, "scratch": 0.3, "pattern": 0.4}},
    {"step_id": "STEP-020", "step_name": "检测2-电子束", "defect_profile": {"particle": 0.3, "scratch": 0.3, "pattern": 0.4}},
]

DEFECT_TYPES = ["particle", "scratch", "pattern"]
WAFER_RADIUS = 150.0


def random_point_in_circle(radius):
    r = radius * math.sqrt(random.random())
    theta = 2 * math.pi * random.random()
    return r * math.cos(theta), r * math.sin(theta)


def cluster_points(center_x, center_y, count, spread=15):
    points = []
    for _ in range(count):
        x = center_x + random.gauss(0, spread)
        y = center_y + random.gauss(0, spread)
        dist = math.sqrt(x * x + y * y)
        if dist <= WAFER_RADIUS:
            points.append((x, y))
    return points


def generate_defects_for_step(step, wafer_id, timestamp, base_count=5):
    defects = []
    profile = step["defect_profile"]

    count_variation = random.randint(0, max(1, base_count))

    anomaly_mode = random.random()
    if anomaly_mode < 0.05:
        count_variation = base_count * random.randint(5, 15)
        print(f"  [ANOMALY] Step {step['step_name']} surge: {count_variation} defects")
    elif anomaly_mode < 0.15:
        count_variation = base_count * random.randint(2, 5)

    spatial_mode = random.random()
    if spatial_mode < 0.6:
        for _ in range(count_variation):
            x, y = random_point_in_circle(WAFER_RADIUS)
            dtype = random.choices(DEFECT_TYPES, weights=[profile["particle"], profile["scratch"], profile["pattern"]])[0]
            severity = round(random.uniform(0.5, 5.0), 2)
            if dtype == "pattern":
                severity *= 1.5
            defects.append({
                "wafer_id": wafer_id,
                "step_id": step["step_id"],
                "defect_type": dtype,
                "x": round(x, 2),
                "y": round(y, 2),
                "severity": round(min(severity, 10.0), 2),
                "timestamp": timestamp.isoformat(),
            })
    elif spatial_mode < 0.8:
        cx, cy = random_point_in_circle(WAFER_RADIUS * 0.7)
        points = cluster_points(cx, cy, count_variation, spread=20)
        for x, y in points:
            dtype = random.choices(DEFECT_TYPES, weights=[profile["particle"], profile["scratch"], profile["pattern"]])[0]
            severity = round(random.uniform(0.5, 5.0), 2)
            defects.append({
                "wafer_id": wafer_id,
                "step_id": step["step_id"],
                "defect_type": dtype,
                "x": round(x, 2),
                "y": round(y, 2),
                "severity": round(min(severity, 10.0), 2),
                "timestamp": timestamp.isoformat(),
            })
    else:
        angle_offset = random.uniform(0, 2 * math.pi)
        r_offset = random.uniform(30, WAFER_RADIUS * 0.8)
        for i in range(count_variation):
            angle = angle_offset + i * (2 * math.pi / max(count_variation, 1))
            x = r_offset * math.cos(angle)
            y = r_offset * math.sin(angle)
            if math.sqrt(x * x + y * y) > WAFER_RADIUS:
                continue
            dtype = random.choices(DEFECT_TYPES, weights=[profile["particle"], profile["scratch"], profile["pattern"]])[0]
            severity = round(random.uniform(0.5, 5.0), 2)
            defects.append({
                "wafer_id": wafer_id,
                "step_id": step["step_id"],
                "defect_type": dtype,
                "x": round(x, 2),
                "y": round(y, 2),
                "severity": round(min(severity, 10.0), 2),
                "timestamp": timestamp.isoformat(),
            })

    return defects


async def init_process_steps(session):
    print("Initializing process steps...")
    steps_data = []
    for step in PROCESS_STEPS:
        steps_data.append({
            "step_id": step["step_id"],
            "step_name": step["step_name"],
            "equipment_id": step["step_id"].replace("STEP", "EQ")[:6] + "-0" + step["step_id"][-2:],
            "equipment_name": step["step_name"],
            "baseline_defect_rate": random.uniform(0.002, 0.015),
            "process_type": step["step_name"].split("-")[0] if "-" in step["step_name"] else "unknown",
        })

    for step in steps_data:
        try:
            async with session.put(f"{API_BASE}/../api/process-steps", json=step) as resp:
                pass
        except Exception:
            pass

    print(f"Prepared {len(steps_data)} process step definitions")


async def init_wafers(session, count=50):
    print(f"Initializing {count} wafers...")
    wafers = []
    for i in range(count):
        wafer_id = f"WF-{i+1:04d}"
        batch_id = f"BATCH-2026-{(i % 5) + 1:02d}"
        wafers.append({
            "wafer_id": wafer_id,
            "batch_id": batch_id,
            "total_steps": 200,
            "current_step": random.randint(1, 200),
        })

    for wafer in wafers:
        try:
            async with session.post(f"{API_BASE}/defects/wafer/init", json=wafer) as resp:
                pass
        except Exception:
            pass

    print(f"Prepared {len(wafers)} wafers")
    return [w["wafer_id"] for w in wafers]


async def simulate_batch(session, wafer_ids, steps_per_wafer=20, base_defects=5):
    total_defects = 0
    total_batches = 0

    for wafer_id in wafer_ids:
        selected_steps = random.sample(PROCESS_STEPS, min(steps_per_wafer, len(PROCESS_STEPS)))

        for step in selected_steps:
            ts = datetime.utcnow() - timedelta(
                hours=random.randint(0, 48),
                minutes=random.randint(0, 59),
            )
            defects = generate_defects_for_step(step, wafer_id, ts, base_defects)

            if not defects:
                continue

            try:
                async with session.post(f"{API_BASE}/defects/bulk", json=defects) as resp:
                    if resp.status == 200:
                        total_defects += len(defects)
                        total_batches += 1
            except Exception as e:
                print(f"Error posting defects: {e}")

        if (wafer_ids.index(wafer_id) + 1) % 10 == 0:
            print(f"  Progress: {wafer_ids.index(wafer_id) + 1}/{len(wafer_ids)} wafers")

    print(f"\nSimulation complete:")
    print(f"  Total defects generated: {total_defects}")
    print(f"  Total batches sent: {total_batches}")


async def run_yield_predictions(session, wafer_ids):
    print("\nRunning yield predictions...")
    for wafer_id in wafer_ids[:10]:
        try:
            async with session.post(f"{API_BASE}/yield/predict", json={"wafer_id": wafer_id}) as resp:
                if resp.status == 200:
                    result = await resp.json()
                    status = "RISK" if result.get("is_risk") else "OK"
                    print(f"  {wafer_id}: predicted yield = {result['predicted_yield']:.1f}% [{status}]")
        except Exception as e:
            print(f"  Error predicting yield for {wafer_id}: {e}")


async def main():
    parser_mode = "full"

    wafer_count = 30
    steps_per_wafer = 15
    base_defects = 8

    print("=" * 60)
    print("AOI Detection Simulator")
    print(f"Mode: {parser_mode}")
    print(f"Wafers: {wafer_count}, Steps/wafer: {steps_per_wafer}, Base defects: {base_defects}")
    print("=" * 60)

    async with aiohttp.ClientSession() as session:
        wafer_ids = [f"WF-{i+1:04d}" for i in range(wafer_count)]

        print("\n[1/3] Generating defect data...")
        await simulate_batch(session, wafer_ids, steps_per_wafer, base_defects)

        print("\n[2/3] Running yield predictions...")
        await run_yield_predictions(session, wafer_ids)

        print("\n[3/3] Simulation complete!")


if __name__ == "__main__":
    asyncio.run(main())
