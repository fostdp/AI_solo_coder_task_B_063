import asyncio
import aiohttp
import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timedelta

import paho.mqtt.client as mqtt


WAFER_RADIUS = 150.0
DEFECT_TYPES = ["particle", "scratch", "pattern"]

PROCESS_TYPE_CONFIG = [
    ("lithography", 30, "光刻", [
        "关键层对准", "金属层曝光", "通孔层图形", "栅极层定义", "互连层图形",
        "接触孔光刻", "钝化层开口", "焊盘层曝光", "切割道对准", "套刻对准",
        "线宽控制曝光", "侧墙图形", "源漏极光刻", "阱区定义", "STI图形",
        "多晶硅栅光刻", "自对准双重图形", "SAQP四重图形", "EUV极紫外曝光", "DUV深紫外曝光",
        "掩模版对准", "聚焦曝光", "剂量控制", "抗反射涂层图形", "底部抗反射层",
        "顶层成像", "双层图形对准", "冻结工艺图形", "侧壁转移图形", "自整合图形",
    ]),
    ("etching", 30, "刻蚀", [
        "栅极刻蚀", "金属刻蚀", "接触孔刻蚀", "通孔刻蚀", "STI刻蚀",
        "多晶硅刻蚀", "氮化硅刻蚀", "氧化硅刻蚀", "侧墙刻蚀", "源漏极刻蚀",
        "阱区刻蚀", "互连线刻蚀", "焊盘开孔刻蚀", "钝化层刻蚀", "切割道刻蚀",
        "高深宽比刻蚀", "选择性刻蚀", "各向异性刻蚀", "反应离子刻蚀", "深反应离子刻蚀",
        "等离子体刻蚀", "湿法刻蚀", "干法刻蚀", "过刻蚀", "终点检测刻蚀",
        "原子层刻蚀", "低温刻蚀", "高温刻蚀", "脉冲等离子刻蚀", "远程等离子刻蚀",
    ]),
    ("deposition", 30, "沉积", [
        "栅氧化沉积", "金属层沉积", "钝化层沉积", "阻挡层沉积", "种子层沉积",
        "侧墙沉积", "应力缓冲层沉积", "介质层沉积", "互连层沉积", "接触层沉积",
        "高K介质沉积", "低K介质沉积", "超低K介质沉积", "氮化硅沉积", "氧化硅沉积",
        "多晶硅沉积", "铜种子层沉积", "钨填充沉积", "铝沉积", "钛沉积",
        "氮化钛沉积", "碳化硅沉积", "掺碳氧化硅沉积", "原子层沉积前驱", "原子层沉积循环",
        "化学气相沉积", "物理气相沉积", "溅射沉积", "外延沉积", "选择性外延沉积",
    ]),
    ("cmp", 20, "CMP", [
        "氧化物抛光", "金属铜抛光", "最终抛光", "钨抛光", "浅槽隔离抛光",
        "多晶硅抛光", "阻挡层抛光", "介质层抛光", "互连层抛光", "接触层抛光",
        "栅极前抛光", "栅极后抛光", "高选择性抛光", "低压力抛光", "高压力抛光",
        "终点检测抛光", "过抛光", "欠抛光修正", "平坦化抛光", "清洗抛光",
    ]),
    ("implant", 20, "离子注入", [
        "源漏极注入", "阱区注入", "阈值调整注入", "沟道注入", "轻掺杂漏注入",
        " halo注入", "口袋效应注入", "深注入", "浅注入", "高能注入",
        "低能注入", "中能注入", "大倾角注入", "小倾角注入", "四极注入",
        "预非晶化注入", "碳共注入", "氮共注入", "锗预非晶化", "剂量控制注入",
    ]),
    ("annealing", 15, "退火", [
        "快速热退火", "尖峰退火", "炉管退火", "激光退火", "毫秒退火",
        "闪光退火", "固相外延退火", "驱入退火", "激活退火", "应力消除退火",
        "界面退火", "吸杂退火", "氧化退火", "氮化退火", "合金退火",
    ]),
    ("cleaning", 25, "清洗", [
        "预光刻清洗", "后刻蚀清洗", "最终清洗", "RCA清洗", "SPM清洗",
        "DHF清洗", "BOE清洗", "超纯水冲洗", "兆声清洗", "刷洗",
        "气相清洗", "干法清洗", "等离子清洗", "紫外臭氧清洗", "旋转清洗",
        "浸泡清洗", "喷雾清洗", "批式清洗", "单片清洗", "边缘清洗",
        "背面清洗", "光阻剥离清洗", "金属污染清洗", "有机物清洗", "颗粒去除清洗",
    ]),
    ("inspection", 30, "检测", [
        "AOI宏观检测", "AOI微观检测", "电子束检测", "暗场检测", "亮场检测",
        "缺陷复查", "套刻精度检测", "线宽测量", "膜厚测量", "电阻率测量",
        "应力测量", "表面粗糙度检测", "颗粒计数检测", "形貌检测", "台阶高度测量",
        "关键尺寸检测", " Overlay检测", "CD-SEM检测", "OCD测量", "椭偏测量",
        "X射线检测", "红外检测", "超声波检测", "热波检测", "光致发光检测",
        "电学测试", "失效分析检测", "可靠性检测", "出货检测", "进料检测",
    ]),
]

EQUIPMENT_VENDORS = {
    "lithography": ["ASML", "Nikon", "Canon"],
    "etching": ["Lam Research", "TEL", "Applied Materials"],
    "deposition": ["Applied Materials", "TEL", "Lam Research"],
    "cmp": ["Applied Materials", "Ebara", "TEL"],
    "implant": ["Applied Materials", "Axcelis", "Nissin"],
    "annealing": ["Applied Materials", "Mattson", "TEL"],
    "cleaning": ["DNS", "TEL", "SSE"],
    "inspection": ["KLA", "Hitachi", "Applied Materials"],
}

DEFECT_PROFILES = {
    "lithography": {"particle": 0.35, "scratch": 0.20, "pattern": 0.45},
    "etching": {"particle": 0.45, "scratch": 0.30, "pattern": 0.25},
    "deposition": {"particle": 0.60, "scratch": 0.15, "pattern": 0.25},
    "cmp": {"particle": 0.25, "scratch": 0.55, "pattern": 0.20},
    "implant": {"particle": 0.45, "scratch": 0.25, "pattern": 0.30},
    "annealing": {"particle": 0.55, "scratch": 0.20, "pattern": 0.25},
    "cleaning": {"particle": 0.75, "scratch": 0.15, "pattern": 0.10},
    "inspection": {"particle": 0.30, "scratch": 0.30, "pattern": 0.40},
}


def generate_process_steps(step_count=200):
    steps = []
    idx = 1
    for ptype, count, cn_prefix, cn_names in PROCESS_TYPE_CONFIG:
        profile = DEFECT_PROFILES[ptype]
        for i in range(min(count, len(cn_names))):
            step_id = f"STEP-{idx:03d}"
            step_name = f"{cn_prefix}{i+1}-{cn_names[i]}"
            steps.append({
                "step_id": step_id,
                "step_name": step_name,
                "process_type": ptype,
                "defect_profile": dict(profile),
            })
            idx += 1
    while len(steps) < step_count:
        ptype, count, cn_prefix, cn_names = random.choice(PROCESS_TYPE_CONFIG)
        step_id = f"STEP-{idx:03d}"
        sub_idx = random.randint(1, count)
        step_name = f"{cn_prefix}{sub_idx}-补充工序"
        profile = DEFECT_PROFILES[ptype]
        steps.append({
            "step_id": step_id,
            "step_name": step_name,
            "process_type": ptype,
            "defect_profile": dict(profile),
        })
        idx += 1
    return steps[:step_count]


def generate_aoi_devices(steps, aoi_per_step=3):
    devices = {}
    for step in steps:
        step_num = step["step_id"].replace("STEP-", "")
        vendors = EQUIPMENT_VENDORS.get(step["process_type"], ["KLA", "Hitachi", "Applied Materials"])
        step_devices = []
        for d in range(1, aoi_per_step + 1):
            device_id = f"EQ-AOI-STEP{step_num}-{d:02d}"
            vendor = vendors[(d - 1) % len(vendors)]
            step_devices.append({
                "device_id": device_id,
                "vendor": vendor,
                "step_id": step["step_id"],
            })
        devices[step["step_id"]] = step_devices
    return devices


def random_point_in_circle(radius):
    r = radius * math.sqrt(random.random())
    theta = 2 * math.pi * random.random()
    return r * math.cos(theta), r * math.sin(theta)


def inject_random(count, profile):
    defects = []
    for _ in range(count):
        x, y = random_point_in_circle(WAFER_RADIUS)
        dtype = random.choices(DEFECT_TYPES, weights=[profile["particle"], profile["scratch"], profile["pattern"]])[0]
        severity = round(random.uniform(0.5, 5.0), 2)
        if dtype == "pattern":
            severity = round(min(severity * 1.5, 10.0), 2)
        defects.append({"x": round(x, 2), "y": round(y, 2), "defect_type": dtype, "severity": severity})
    return defects


def inject_clustered(count, profile):
    defects = []
    num_clusters = max(1, random.randint(1, 4))
    per_cluster = max(1, count // num_clusters)
    for _ in range(num_clusters):
        cx, cy = random_point_in_circle(WAFER_RADIUS * 0.7)
        spread = random.uniform(8, 25)
        for _ in range(per_cluster):
            x = cx + random.gauss(0, spread)
            y = cy + random.gauss(0, spread)
            if math.sqrt(x * x + y * y) > WAFER_RADIUS:
                continue
            dtype = random.choices(DEFECT_TYPES, weights=[profile["particle"], profile["scratch"], profile["pattern"]])[0]
            severity = round(random.uniform(0.5, 5.0), 2)
            if dtype == "pattern":
                severity = round(min(severity * 1.5, 10.0), 2)
            defects.append({"x": round(x, 2), "y": round(y, 2), "defect_type": dtype, "severity": severity})
    return defects


def inject_ring(count, profile):
    defects = []
    ring_radius = random.uniform(30, WAFER_RADIUS * 0.85)
    ring_spread = random.uniform(2, 8)
    for _ in range(count):
        angle = random.uniform(0, 2 * math.pi)
        r = ring_radius + random.gauss(0, ring_spread)
        if r < 0 or r > WAFER_RADIUS:
            continue
        x = r * math.cos(angle)
        y = r * math.sin(angle)
        dtype = random.choices(DEFECT_TYPES, weights=[profile["particle"], profile["scratch"], profile["pattern"]])[0]
        severity = round(random.uniform(0.5, 5.0), 2)
        if dtype == "pattern":
            severity = round(min(severity * 1.5, 10.0), 2)
        defects.append({"x": round(x, 2), "y": round(y, 2), "defect_type": dtype, "severity": severity})
    return defects


def inject_scratch_line(count, profile):
    defects = []
    angle = random.uniform(0, 2 * math.pi)
    start_r = random.uniform(-WAFER_RADIUS * 0.8, WAFER_RADIUS * 0.8)
    cx = start_r * math.cos(angle + math.pi / 2)
    cy = start_r * math.sin(angle + math.pi / 2)
    dx = math.cos(angle)
    dy = math.sin(angle)
    line_spread = random.uniform(1, 5)
    for _ in range(count):
        t = random.uniform(-WAFER_RADIUS, WAFER_RADIUS)
        x = cx + t * dx + random.gauss(0, line_spread)
        y = cy + t * dy + random.gauss(0, line_spread)
        if math.sqrt(x * x + y * y) > WAFER_RADIUS:
            continue
        dtype = random.choices(DEFECT_TYPES, weights=[profile["particle"] * 0.5, profile["scratch"] * 2.0, profile["pattern"]])[0]
        severity = round(random.uniform(1.0, 7.0), 2)
        defects.append({"x": round(x, 2), "y": round(y, 2), "defect_type": dtype, "severity": severity})
    return defects


INJECTION_MODES = {
    "random": inject_random,
    "clustered": inject_clustered,
    "ring": inject_ring,
    "scratch_line": inject_scratch_line,
}


def generate_defects(step, wafer_id, device_id, timestamp, injection_mode, base_count=5):
    profile = step["defect_profile"]
    count = random.randint(1, max(1, base_count * 2))

    if injection_mode == "mixed":
        if random.random() < 0.05:
            count = base_count * random.randint(5, 15)
        mode_key = random.choice(list(INJECTION_MODES.keys()))
        injector = INJECTION_MODES[mode_key]
    else:
        injector = INJECTION_MODES.get(injection_mode, inject_random)

    raw_defects = injector(count, profile)

    defects = []
    for d in raw_defects:
        defects.append({
            "wafer_id": wafer_id,
            "step_id": step["step_id"],
            "device_id": device_id,
            "defect_type": d["defect_type"],
            "x": d["x"],
            "y": d["y"],
            "severity": d["severity"],
            "timestamp": timestamp.isoformat(),
        })
    return defects


def generate_wafer_id(date_str, index):
    return f"WF-{date_str}-{index:05d}"


def generate_batch_id(date_str, batch_index):
    return f"BATCH-{date_str}-{batch_index:02d}"


class ProgressTracker:
    def __init__(self, total):
        self.total = total
        self.completed = 0
        self.start_time = time.time()
        self.total_defects = 0

    def update(self, count=1, defects=0):
        self.completed += count
        self.total_defects += defects
        elapsed = time.time() - self.start_time
        if elapsed > 0 and self.completed > 0:
            rate = self.completed / elapsed
            remaining = self.total - self.completed
            eta = remaining / rate if rate > 0 else 0
            print(
                f"\r  Progress: {self.completed}/{self.total} "
                f"| Throughput: {rate:.1f} wafers/sec "
                f"| ETA: {eta:.0f}s "
                f"| Defects: {self.total_defects}",
                end="", flush=True,
            )

    def finish(self):
        elapsed = time.time() - self.start_time
        rate = self.completed / elapsed if elapsed > 0 else 0
        print(
            f"\n  Completed: {self.completed} wafers in {elapsed:.1f}s "
            f"| Avg throughput: {rate:.1f} wafers/sec "
            f"| Total defects: {self.total_defects}"
        )


class MqttPublisher:
    def __init__(self, broker, port):
        self.broker = broker
        self.port = port
        self.client = mqtt.Client(client_id=f"aoi-sim-{random.randint(1000,9999)}", clean_session=True, protocol=mqtt.MQTTv311)
        self.client.max_inflight_messages_set(5000)
        self.connected = False

    def connect(self):
        try:
            self.client.connect(self.broker, self.port, keepalive=60)
            self.client.loop_start()
            self.connected = True
            print(f"  MQTT connected to {self.broker}:{self.port}")
        except Exception as e:
            print(f"  MQTT connection failed: {e}")
            self.connected = False

    def publish(self, step_id, device_id, defects):
        if not self.connected:
            return False
        topic = f"wafer/aoi/defects/{step_id}/{device_id}"
        payload = json.dumps(defects)
        result = self.client.publish(topic, payload, qos=1)
        return result.rc == mqtt.MQTT_ERR_SUCCESS

    def disconnect(self):
        if self.connected:
            self.client.loop_stop()
            self.client.disconnect()
            self.connected = False


class ApiPublisher:
    def __init__(self, api_base, batch_size):
        self.api_base = api_base
        self.batch_size = batch_size
        self.session = None

    async def init_session(self):
        self.session = aiohttp.ClientSession()

    async def close_session(self):
        if self.session:
            await self.session.close()
            self.session = None

    async def publish_batch(self, defects):
        if not self.session or not defects:
            return False
        try:
            async with self.session.post(f"{self.api_base}/defects/bulk", json=defects) as resp:
                return resp.status == 200
        except Exception as e:
            print(f"\n  API publish error: {e}")
            return False


async def run_api_mode(steps, devices, config):
    publisher = ApiPublisher(config["api_base"], config["batch_size"])
    await publisher.init_session()

    date_str = datetime.utcnow().strftime("%Y%m%d")
    total_wafers = config["wafer_count"]
    batch_size = config["batch_size"]
    injection = config["injection"]
    tracker = ProgressTracker(total_wafers)

    buffer = []
    buffer_defect_count = 0

    for wi in range(total_wafers):
        wafer_id = generate_wafer_id(date_str, wi + 1)
        batch_idx = (wi // 50) + 1
        batch_id = generate_batch_id(date_str, batch_idx)

        if config["duration_hours"]:
            ts = datetime.utcnow() - timedelta(
                hours=random.randint(0, config["duration_hours"]),
                minutes=random.randint(0, 59),
                seconds=random.randint(0, 59),
            )
        else:
            ts = datetime.utcnow() - timedelta(
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59),
            )

        selected_steps = random.sample(steps, min(config["step_count"], len(steps)))

        for step in selected_steps:
            step_devices = devices.get(step["step_id"], [])
            if not step_devices:
                continue
            device = random.choice(step_devices)
            defects = generate_defects(step, wafer_id, device["device_id"], ts, injection, base_count=8)
            buffer.extend(defects)
            buffer_defect_count += len(defects)

            if len(buffer) >= batch_size:
                await publisher.publish_batch(buffer)
                tracker.update(count=0, defects=buffer_defect_count)
                buffer_defect_count = 0
                buffer = []

        tracker.update(count=1, defects=0)

    if buffer:
        await publisher.publish_batch(buffer)
        tracker.update(count=0, defects=buffer_defect_count)

    tracker.finish()
    await publisher.close_session()


def run_mqtt_mode(steps, devices, config):
    publisher = MqttPublisher(config["mqtt_broker"], config["mqtt_port"])
    publisher.connect()

    if not publisher.connected:
        print("  Falling back to API mode...")
        asyncio.run(run_api_mode(steps, devices, config))
        return

    date_str = datetime.utcnow().strftime("%Y%m%d")
    total_wafers = config["wafer_count"]
    injection = config["injection"]
    tracker = ProgressTracker(total_wafers)

    for wi in range(total_wafers):
        wafer_id = generate_wafer_id(date_str, wi + 1)
        batch_idx = (wi // 50) + 1
        batch_id = generate_batch_id(date_str, batch_idx)

        if config["duration_hours"]:
            ts = datetime.utcnow() - timedelta(
                hours=random.randint(0, config["duration_hours"]),
                minutes=random.randint(0, 59),
                seconds=random.randint(0, 59),
            )
        else:
            ts = datetime.utcnow() - timedelta(
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59),
            )

        selected_steps = random.sample(steps, min(config["step_count"], len(steps)))

        for step in selected_steps:
            step_devices = devices.get(step["step_id"], [])
            if not step_devices:
                continue
            device = random.choice(step_devices)
            defects = generate_defects(step, wafer_id, device["device_id"], ts, injection, base_count=8)
            if defects:
                publisher.publish(step["step_id"], device["device_id"], defects)
                tracker.update(count=0, defects=len(defects))

        tracker.update(count=1, defects=0)

    time.sleep(1)
    tracker.finish()
    publisher.disconnect()


def load_config():
    return {
        "wafer_count": int(os.environ.get("WAFER_COUNT", "100000")),
        "step_count": int(os.environ.get("STEP_COUNT", "200")),
        "aoi_per_step": int(os.environ.get("AOI_PER_STEP", "3")),
        "batch_size": int(os.environ.get("BATCH_SIZE", "500")),
        "injection": os.environ.get("DEFECT_INJECTION", "mixed"),
        "api_base": os.environ.get("API_BASE", "http://localhost:8000/api"),
        "mqtt_broker": os.environ.get("MQTT_BROKER", "localhost"),
        "mqtt_port": int(os.environ.get("MQTT_PORT", "1883")),
        "interval_seconds": int(os.environ.get("INTERVAL_SECONDS", "86400")),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="AOI Defect Simulator")
    parser.add_argument("--mode", choices=["mqtt", "api"], default=None)
    parser.add_argument("--wafers", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--injection", choices=["random", "clustered", "ring", "scratch_line", "mixed"], default=None)
    parser.add_argument("--duration", type=float, default=None, help="Duration in hours for daily cycle simulation")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config()

    if args.wafers is not None:
        config["wafer_count"] = args.wafers
    if args.steps is not None:
        config["step_count"] = args.steps
    if args.injection is not None:
        config["injection"] = args.injection
    config["duration_hours"] = args.duration

    mode = args.mode
    if mode is None:
        mqtt_broker = config["mqtt_broker"]
        mode = "mqtt" if mqtt_broker else "api"

    steps = generate_process_steps(config["step_count"])
    devices = generate_aoi_devices(steps, config["aoi_per_step"])

    total_devices = sum(len(v) for v in devices.values())

    print("=" * 70)
    print("  AOI Defect Simulator - Production Mode")
    print("=" * 70)
    print(f"  Mode:           {mode.upper()}")
    print(f"  Wafers:         {config['wafer_count']:,}")
    print(f"  Process Steps:  {len(steps)}")
    print(f"  AOI Devices:    {total_devices}")
    print(f"  Batch Size:     {config['batch_size']}")
    print(f"  Injection:      {config['injection']}")
    if config["duration_hours"]:
        print(f"  Duration:       {config['duration_hours']}h")
    if mode == "mqtt":
        print(f"  MQTT Broker:    {config['mqtt_broker']}:{config['mqtt_port']}")
    else:
        print(f"  API Base:       {config['api_base']}")
    print("=" * 70)

    print("\n  Process Step Summary:")
    type_counts = {}
    for s in steps:
        pt = s["process_type"]
        type_counts[pt] = type_counts.get(pt, 0) + 1
    for pt, cnt in type_counts.items():
        print(f"    {pt:12s}: {cnt} steps")
    print()

    if mode == "mqtt":
        run_mqtt_mode(steps, devices, config)
    else:
        asyncio.run(run_api_mode(steps, devices, config))

    print("\n  Simulation finished.")


if __name__ == "__main__":
    main()
