# 半导体晶圆缺陷检测与良率预测系统

Wafer Defect Detection & Yield Prediction System v2.0

## 架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        Nginx (Reverse Proxy)                    │
│                    Gzip / CDN Cache / :80                        │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                 FastAPI (gunicorn + uvicorn workers)             │
│  ┌─────────────┐  ┌───────────────┐  ┌────────────────────┐    │
│  │mqtt_ingestor │  │yield_predictor│  │root_cause_analyzer │    │
│  │ MQTT接收+校验 │  │ 特征提取+预测  │  │ 缺陷聚类+设备推理   │    │
│  └──────┬──────┘  └───────┬───────┘  └─────────┬──────────┘    │
│         │                 │                     │               │
│         ▼                 ▼                     ▼               │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Redis Stream (消息总线)                       │   │
│  │  wafer.defects.raw → wafer.yield.predicted               │   │
│  │                    → wafer.root_cause.analyzed            │   │
│  └──────────────────────────┬───────────────────────────────┘   │
│                             │                                   │
│  ┌──────────────────────────▼───────────────────────────────┐   │
│  │              alarm_aggregator (告警聚合+推送)              │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
         │              │                │              │
    ┌────▼────┐   ┌─────▼─────┐   ┌─────▼─────┐  ┌────▼────┐
    │ MongoDB │   │   Redis   │   │MQTT Broker │  │  AOI    │
    │  分片存储 │   │  Stream   │   │ Mosquitto  │  │ 模拟器   │
    └─────────┘   └───────────┘   └────────────┘  └─────────┘
```

### 模块职责

| 模块 | 文件 | 职责 |
|------|------|------|
| mqtt_ingestor | `backend/modules/mqtt_ingestor.py` | MQTT消息接收、AOI数据校验、批量写入DB、发布到Redis Stream |
| yield_predictor | `backend/modules/yield_predictor.py` | 配置驱动特征提取、LightGBM→XGBoost→启发式降级预测 |
| root_cause_analyzer | `backend/modules/root_cause_analyzer.py` | DBSCAN缺陷空间聚类、DecisionTree设备关联推理 |
| alarm_aggregator | `backend/modules/alarm_aggregator.py` | 订阅Stream自动告警、企业微信5分钟聚合推送 |

### Redis Stream 拓扑

```
AOI设备 → MQTT → mqtt_ingestor ──XADD──→ wafer.defects.raw
                                            │
                          yield_predictor ←──XREADGROUP──┘
                                │
                                └──XADD──→ wafer.yield.predicted
                                              │
                          alarm_aggregator ←──XREADGROUP──┘
                                              │
                   root_cause_analyzer ←──XREADGROUP──┘
                          │
                          └──XADD──→ wafer.root_cause.analyzed
                                        │
                    alarm_aggregator ←──XREADGROUP──┘
```

## 快速部署

### 前置条件

- Docker 20.10+
- Docker Compose v2.0+

### 一键启动

```bash
# 克隆项目
git clone <repo-url> && cd wafer-defect-system

# 启动所有服务
docker compose up -d

# 查看服务状态
docker compose ps

# 查看日志
docker compose logs -f fastapi
```

服务启动后：
- 前端界面: http://localhost
- API文档: http://localhost/docs
- 健康检查: http://localhost/api/health

### 单独构建

```bash
# 仅构建FastAPI
docker compose build fastapi

# 仅启动基础设施
docker compose up -d mongodb redis mqtt-broker

# 本地运行FastAPI（开发模式）
cd backend
pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8000
```

### 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MONGO_URI` | `mongodb://localhost:27017` | MongoDB连接串 |
| `REDIS_URL` | `redis://localhost:6379` | Redis连接串 |
| `MQTT_BROKER_HOST` | `localhost` | MQTT Broker地址 |
| `MQTT_BROKER_PORT` | `1883` | MQTT Broker端口 |
| `GUNICORN_WORKERS` | `CPU*2+1` | gunicorn worker数 |
| `GUNICORN_TIMEOUT` | `120` | worker超时(秒) |

## AOI模拟器

### 配置参数

| 参数 | 环境变量 | 默认值 | 说明 |
|------|----------|--------|------|
| 发布模式 | `--mode` | `mqtt` | `mqtt` 或 `api` |
| 晶圆数量 | `--wafers` / `WAFER_COUNT` | `100000` | 每日晶圆数 |
| 工序数量 | `--steps` / `STEP_COUNT` | `200` | 工艺工序数 |
| 每步AOI设备 | `AOI_PER_STEP` | `3` | 每道工序AOI设备数 |
| 批量大小 | `BATCH_SIZE` | `500` | 每批缺陷数 |
| 缺陷注入 | `--injection` / `DEFECT_INJECTION` | `mixed` | 缺陷空间模式 |
| 运行时长 | `--duration` | `24` | 模拟时长(小时) |

### 缺陷注入模式

| 模式 | 说明 |
|------|------|
| `random` | 均匀随机分布 — 模拟环境颗粒物污染 |
| `clustered` | 高斯聚类分布 — 模拟局部工艺异常 |
| `ring` | 环形分布 — 模拟CMP研磨不均 |
| `scratch_line` | 线性划痕 — 模拟机械划伤 |
| `mixed` | 混合模式(5%异常浪涌) — 生产环境综合模拟 |

### Docker运行

```bash
# 一键模拟10万片晶圆(默认)
docker compose run aoi-simulator

# 自定义参数: 1万片晶圆, 集群模式, MQTT发布
docker compose run -e WAFER_COUNT=10000 -e DEFECT_INJECTION=clustered aoi-simulator

# API模式发布(无需MQTT)
docker compose run aoi-simulator python aoi_simulator.py --mode api --wafers 1000
```

### 本地运行

```bash
cd scripts
pip install aiohttp paho-mqtt pyyaml

# MQTT模式, 10万片/日
python aoi_simulator.py --mode mqtt --wafers 100000

# API模式, 1万片, 集群注入
python aoi_simulator.py --mode api --wafers 10000 --injection clustered

# 持续运行8小时
python aoi_simulator.py --mode mqtt --duration 8
```

## MongoDB分片策略

| 集合 | 分片键 | 理由 |
|------|--------|------|
| `defects` | `{wafer_id: 1, step_id: 1}` | 按晶圆+工序分片, 支持高频写入 |
| `wafers` | `{wafer_id: 1}` | 按晶圆ID哈希分片 |
| `yield_predictions` | `{wafer_id: 1, timestamp: 1}` | 按晶圆+时间范围查询 |
| `alerts` | `{level: 1, timestamp: 1}` | 按告警级别+时间查询 |

### 索引

- `defects`: wafer_id, step_id, defect_type, timestamp, 复合(wafer_id+step_id), 复合(step_id+timestamp)
- `wafers`: wafer_id(unique), batch_id, status, 复合(status+predicted_yield)
- `alerts`: level, timestamp, status, 复合(status+level), 复合(step_id+status)
- `yield_predictions`: wafer_id, timestamp, 复合(wafer_id+timestamp), is_risk

## 前端优化

- **Gzip压缩**: Nginx层和FastAPI GZipMiddleware双重压缩(min_size=1000)
- **CDN缓存**: 静态资源(js/css 30天, 图片/字体 90天), Cache-Control: public, immutable
- **组件化**: `wafer_map.js`(Canvas+WebGL晶圆图) + `process_analysis.js`(Chart.js工序分析)

## 配置文件

模型参数全部从 `backend/config/model_config.yaml` 加载:

- 特征列表与默认值
- LightGBM/XGBoost训练参数
- DBSCAN聚类参数(eps, min_samples)
- DecisionTree参数
- Redis Stream名称和消费者组
- MQTT连接参数
- 告警聚合间隔

## API端点

| 路径 | 方法 | 说明 |
|------|------|------|
| `/api/health` | GET | 健康检查 |
| `/api/defects/wafer/list` | GET | 晶圆列表 |
| `/api/defects/wafer/{id}/defects` | GET | 晶圆缺陷列表 |
| `/api/defects/wafer/{id}/heatmap` | GET | 缺陷热力图 |
| `/api/defects/bulk` | POST | 批量创建缺陷 |
| `/api/yield/predict` | POST | 良率预测 |
| `/api/yield/history/{id}` | GET | 预测历史 |
| `/api/yield/risk-batches` | GET | 风险批次 |
| `/api/root-cause/analyze` | POST | 根因分析 |
| `/api/alerts` | GET | 告警列表 |
| `/api/dashboard/summary` | GET | 仪表盘摘要 |
| `/api/dashboard/defect-trend` | GET | 缺陷趋势 |
| `/api/dashboard/step-yield-ranking` | GET | 工序良率排名 |
| `/api/dashboard/equipment-anomaly-ranking` | GET | 设备异常排名 |
