# 可视化量化研究平台（quant-platform）

本地可视化量化研究与回测工作台，默认策略已锁定为 **三等分冠军组合**（`three_asset_champion`），同时完整保留原有的分歧战法（`divergence_tactic` / `divergence_flow` / `gap_t_tactic`）、动量策略、双均线策略、实时盯盘与持仓管理模块。

---

## 默认策略：三等分冠军组合（`three_asset_champion`）

- **默认配置**：95% 三等分（A 股 46 维 5 种子装袋选股 `1/3` + 黄金 ETF `518880.SH` `1/3` + 纳指 100 ETF `513100.SH` `1/3`）+ `5%` 现金底仓，`±2` 个百分点再平衡带，10 万元整手标准口径。
- **审计成绩（2018–2025，20 个入场起点汇总）**：
  - **1× 真实成本**：8 年年化中位数 **+20.58%**，最差最大回撤 **−12.70%**（20/20 起点 ≤ 15%），近三年（2023–2025）年化 **+40.24%**，夏普 **1.60**。
  - **2× 双倍压力**：8 年年化中位数 **+19.28%**，最差最大回撤 **−13.05%**（20/20 起点 ≤ 15%），近三年年化 **+38.05%**，夏普 **1.51**。
- **双模式运行**：
  - **本地实时引擎**：存在本地行情与冻结预测缓存时，支持真实 Numba 整手回放（支持自定义权重、再平衡带、入场起点偏移 0–19 与任意子区间）。
  - **离线快照模式**：净克隆无本地数据库时，自动读取随仓快照 [`web/champion-snapshot.json`](./web/champion-snapshot.json)，支持总览图表、1×/2× 切换、策略对比、JSON 导出以及 10 万元标准起点 0 回测；对于不支持的本金或自定义参数严格返回 HTTP 400，绝不做线性缩放伪造。

---

## 快速启动

```powershell
cd quant-platform
python start_platform.py
# 或
.\run.ps1
```

启动后访问：`http://127.0.0.1:8765`

可选参数：

```powershell
python start_platform.py --host 127.0.0.1 --port 8765
```

---

## 核心 API

- `GET /api/health`：服务健康检查
- `GET /api/strategies`：策略列表及 `default_strategy`（默认 `three_asset_champion`）
- `GET /api/champion`：三等分冠军审计快照、年度表现、20 起点分布与实时引擎可用状态
- `POST /api/backtests`：运行回测（冠军组合走实时整手引擎或离线快照严格校验；其余策略走原有回测引擎）
- `GET /api/backtests/{id}`：查询历史回测结果
- `GET /api/stocks/search?q=平安`：搜索本地股票
- `POST /api/data/download`：下载日线行情到本地 SQLite
- `GET /api/market-data/daily?symbol=000001.SZ&start_date=2020-01-01&end_date=2024-12-31`：查询日线行情

---

## 常用脚本与测试

```powershell
# 1. 运行全量后端与冠军 API 单元测试
python -m pytest -q tests/

# 2. 浏览器端到端验收（冠军双模式 + 旧版回归）
python tests/check_champion_frontend.py

# 3. 具备本地 R91 缓存时重新生成离线快照
python scripts/export_champion_snapshot.py

# 4. 下载本地非 ST A 股日线数据（可选，使用 BaoStock 免费数据源）
python scripts/download_non_st_baostock.py --start-date 2020-01-01 --end-date 2025-12-31
```

---

## 回测与风险声明

- 本项目仅供个人量化研究与历史数据回测分析使用，不构成任何投资建议。
- 历史回测表现不代表未来真实收益；页面已明示成本假设、审计状态、研究双参考硬门槛未晋级披露及离线快照限制。
