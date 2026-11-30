"""生成 PM2.5 预测模型的实际应用演示页面。

加载训练好的 MindSpore MLP，
从测试集中挑出几个有代表性的日期，展示：
    输入特征 → 预测浓度 → 空气质量等级 → 行动建议

页面包含：
    - KPI 指标行（R² / RMSE / MAE）
    - 测试集「真实值 vs 预测值」折线图（含悬停 tooltip + 案例标记）
    - 案例选择按钮 + 详情面板

运行：
    python demo_application.py

输出：
    results/demo_cases.json
    results/demo_应用演示.html
"""

import json
from pathlib import Path

import mindspore as ms
import mindspore.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from mindspore_mlp import MLPRegressor, predict_batches, select_features, load_config

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "output"
RESULT_DIR = BASE_DIR / "results"

FEATURE_TABLE = DATA_DIR / "feature_table_chengdu.csv"
FEATURE_META = DATA_DIR / "feature_meta.json"
MLP_RESULT = RESULT_DIR / "mindspore_mlp_results.json"


def level_of(value):
    """把 PM2.5 日均浓度映射为空气质量等级和建议。"""
    if value <= 35:
        return "优", "#1D9E75", "适合户外活动，无需特别防护。"
    if value <= 75:
        return "良", "#639922", "一般人群可正常活动，敏感人群留意变化。"
    if value <= 115:
        return "轻度污染", "#BA7517", "儿童、老人及呼吸疾病患者减少长时间户外运动。"
    if value <= 150:
        return "中度污染", "#D85A30", "建议减少户外活动，外出可佩戴口罩。"
    if value <= 250:
        return "重度污染", "#A32D2D", "停止户外体育课，敏感人群尽量留在室内。"
    return "严重污染", "#791F1F", "启动应急响应，避免户外活动，必要时室内开启净化设备。"


def unique_pick(candidates, used, fallback_order):
    """挑一个还没用过的索引，避免几个案例重复同一天。"""
    for idx in list(candidates) + list(fallback_order):
        if int(idx) not in used:
            used.add(int(idx))
            return int(idx)
    return int(fallback_order[0])


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    with open(FEATURE_META, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(MLP_RESULT, "r", encoding="utf-8") as f:
        mlp_result = json.load(f)

    features = select_features(meta["feature_cols"])
    target = meta["target"]
    cfg = mlp_result["best_params"]
    ckpt_path = BASE_DIR / mlp_result["checkpoint"]

    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    ms.set_seed(42)

    df = pd.read_csv(FEATURE_TABLE, parse_dates=["date_d"])
    n = len(df)
    cfg_fixed = load_config()
    train_end = cfg_fixed.get("train_end", int(n * 0.7))
    val_end = cfg_fixed.get("val_end", int(n * 0.85))
    test_end = cfg_fixed.get("test_end", n)
    train, test = df.iloc[:train_end], df.iloc[val_end:test_end]

    x_scaler = StandardScaler()
    X_train = x_scaler.fit_transform(train[features].values)
    X_test = x_scaler.transform(test[features].values).astype(np.float32)
    y_test = test[target].values

    y_scaler = StandardScaler()
    y_scaler.fit(train[target].values.reshape(-1, 1))

    net = MLPRegressor(
        len(features),
        hidden1=cfg["hidden1"],
        hidden2=cfg["hidden2"],
        dropout=cfg["dropout"],
    )
    ms.load_param_into_net(net, ms.load_checkpoint(str(ckpt_path)))
    net.set_train(False)

    pred_s = predict_batches(net, X_test).reshape(-1, 1)
    pred = y_scaler.inverse_transform(pred_s).ravel()

    # 挑代表性案例：重污染、空气好、典型日、误差最大日、最近一天
    used = set()
    order = np.arange(len(y_test))
    cases_index = {}
    cases_index["高污染日"] = unique_pick([np.argmax(y_test)], used, order)
    cases_index["清洁日"] = unique_pick([np.argmin(y_test)], used, order)
    cases_index["典型日"] = unique_pick([np.argsort(np.abs(y_test - np.median(y_test)))[0]], used, order)
    cases_index["预测偏差最大日"] = unique_pick([np.argmax(np.abs(pred - y_test))], used, order)
    cases_index["最近一天"] = unique_pick([len(y_test) - 1], used, order)

    key_features = [
        "PM2.5_lag1", "PM10_lag1", "PM2.5_rolling_mean_7",
        "wind_speed_10m", "relative_humidity_2m", "ventilation_proxy",
    ]
    key_feature_labels = {
        "PM2.5_lag1": "昨日 PM2.5",
        "PM10_lag1": "昨日 PM10",
        "PM2.5_rolling_mean_7": "近 7 天 PM2.5 均值",
        "wind_speed_10m": "风速",
        "relative_humidity_2m": "相对湿度",
        "ventilation_proxy": "通风系数",
    }

    cases = []
    for name, idx in cases_index.items():
        value = float(pred[idx])
        level, color, advice = level_of(value)
        cases.append({
            "name": name,
            "idx": int(idx),
            "date": test["date_d"].iloc[idx].strftime("%Y-%m-%d"),
            "predicted": round(value, 1),
            "actual": round(float(y_test[idx]), 1),
            "error": round(abs(float(pred[idx] - y_test[idx])), 1),
            "level": level,
            "color": color,
            "advice": advice,
            "features": [
                {"label": key_feature_labels[f], "value": round(float(test[f].iloc[idx]), 2)}
                for f in key_features
            ],
        })

    # 折线图数据：全测试集真实值 vs 预测值
    chart = {
        "dates": [d.strftime("%Y-%m-%d") for d in test["date_d"]],
        "actual": [round(float(v), 1) for v in y_test],
        "predicted": [round(float(v), 1) for v in pred],
    }

    demo = {
        "model": "MindSpore MLP",
        "test_r2": mlp_result["test_metrics"]["r2"],
        "test_rmse": mlp_result["test_metrics"]["rmse"],
        "test_mae": mlp_result["test_metrics"]["mae"],
        "cases": cases,
    }
    with open(RESULT_DIR / "demo_cases.json", "w", encoding="utf-8") as f:
        json.dump(demo, f, ensure_ascii=False, indent=2)

    # 注入动态数据
    cases_js = json.dumps(cases, ensure_ascii=False)
    chart_js = json.dumps(chart, ensure_ascii=False)
    r2 = demo["test_r2"]
    rmse = demo["test_rmse"]
    mae = demo["test_mae"]

    html = HTML_TEMPLATE
    html = html.replace("__CASES__", cases_js)
    html = html.replace("__CHART__", chart_js)
    html = html.replace("__R2__", f"{r2:.4f}")
    html = html.replace("__RMSE__", f"{rmse:.2f}")
    html = html.replace("__MAE__", f"{mae:.2f}")

    with open(RESULT_DIR / "demo_应用演示.html", "w", encoding="utf-8") as f:
        f.write(html)

    print("演示案例：")
    for c in cases:
        print(f"  {c['name']} {c['date']}: 预测 {c['predicted']} μg/m³ ({c['level']}), 真实 {c['actual']}")
    print(f"页面已保存：{RESULT_DIR / 'demo_应用演示.html'}")


HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>成都 PM2.5 预测模型 · 应用演示</title>
<style>
  :root {
    color-scheme: light;
    --page: #f9f9f7;
    --surface: #fcfcfb;
    --ink-1: #0b0b0b;
    --ink-2: #52514e;
    --ink-3: #898781;
    --grid: #e1e0d9;
    --baseline: #c3c2b7;
    --series-pred: #2a78d6;    /* 预测值 */
    --series-actual: #eb6834;  /* 真实值 */
    --ring: rgba(11, 11, 11, 0.10);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 28px 18px 48px;
    background: var(--page);
    color: var(--ink-1);
    font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
    line-height: 1.6;
  }
  .wrap { max-width: 960px; margin: 0 auto; }
  header h1 { font-size: 24px; margin: 0 0 6px; }
  header .sub { color: var(--ink-2); font-size: 14px; margin: 0 0 24px; }

  /* KPI 行 */
  .kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 20px; }
  .kpi {
    background: var(--surface); border: 1px solid var(--ring);
    border-radius: 12px; padding: 16px 18px;
  }
  .kpi .label { display: block; color: var(--ink-2); font-size: 13px; margin-bottom: 4px; }
  .kpi .value { font-size: 30px; font-weight: 600; letter-spacing: -0.01em; }
  .kpi .value small { font-size: 15px; font-weight: 400; color: var(--ink-3); }
  .kpi .note { display: block; color: var(--ink-3); font-size: 12px; margin-top: 2px; }

  .card { background: var(--surface); border: 1px solid var(--ring); border-radius: 14px; padding: 22px 24px; margin-bottom: 20px; }
  .card h2 { font-size: 16px; margin: 0 0 14px; }
  .card-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  .card-head h2 { margin: 0; }

  /* 图例 */
  .legend { display: flex; gap: 16px; font-size: 13px; color: var(--ink-2); }
  .legend .key { display: inline-flex; align-items: center; gap: 6px; }
  .legend .linekey { width: 16px; height: 0; border-top: 3px solid; border-radius: 2px; }

  /* 图表 */
  .chart-wrap { position: relative; }
  .chart-wrap svg { display: block; width: 100%; height: auto; }
  .tooltip {
    position: absolute; pointer-events: none; display: none;
    background: var(--ink-1); color: #fcfcfb; border-radius: 8px;
    padding: 8px 12px; font-size: 12px; line-height: 1.5; white-space: nowrap;
    box-shadow: 0 4px 16px rgba(0,0,0,0.18);
  }
  .tooltip .t-title { opacity: 0.75; font-size: 11px; }
  .tooltip .t-row { display: flex; gap: 8px; align-items: center; }
  .tooltip .t-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

  /* 案例按钮 */
  .cases { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }
  .case-btn {
    text-align: left; cursor: pointer; border: 1px solid var(--ring);
    background: var(--surface); border-radius: 10px; padding: 12px 14px;
    font-size: 13px; color: var(--ink-1); transition: border-color .15s, background .15s;
  }
  .case-btn:hover { border-color: var(--ink-3); }
  .case-btn.active { background: #eef4fd; border-color: var(--series-pred); }
  .case-btn .c-name { font-weight: 600; }
  .case-btn .c-date { color: var(--ink-3); font-size: 12px; }
  .case-btn .c-pred { margin-top: 6px; font-size: 13px; font-weight: 600; display: flex; align-items: center; gap: 6px; }
  .case-btn .c-dot { width: 9px; height: 9px; border-radius: 50%; flex: none; }

  /* 详情面板 */
  .panel { display: grid; grid-template-columns: 1.4fr 1fr; gap: 24px; }
  @media (max-width: 720px) {
    .kpis { grid-template-columns: 1fr; }
    .cases { grid-template-columns: repeat(2, 1fr); }
    .panel { grid-template-columns: 1fr; }
  }
  .panel .date { color: var(--ink-2); font-size: 14px; margin-bottom: 2px; }
  .hero { font-size: 56px; font-weight: 600; line-height: 1.05; letter-spacing: -0.02em; }
  .hero small { font-size: 18px; font-weight: 400; color: var(--ink-3); }
  .badge { display: inline-flex; align-items: center; gap: 8px; margin-top: 12px; padding: 6px 14px; border-radius: 999px; font-weight: 600; font-size: 14px; }
  .badge .dot { width: 10px; height: 10px; border-radius: 50%; }
  .cmp { margin-top: 18px; font-size: 13px; color: var(--ink-2); }
  .cmp .bars { margin-top: 10px; }
  .cmp .bar-row { display: grid; grid-template-columns: 62px 1fr 52px; align-items: center; gap: 10px; margin-bottom: 8px; font-size: 12px; }
  .cmp .bar-track { background: #ecece7; border-radius: 4px; height: 14px; }
  .cmp .bar-fill { height: 14px; border-radius: 4px; }
  .cmp .bar-val { text-align: right; font-variant-numeric: tabular-nums; }
  .feat { font-size: 13px; color: var(--ink-1); }
  .feat table { width: 100%; border-collapse: collapse; }
  .feat td { padding: 5px 0; border-bottom: 1px solid var(--grid); font-variant-numeric: tabular-nums; }
  .feat td:last-child { text-align: right; color: var(--ink-2); }
  .feat .feat-label { color: var(--ink-2); }
  .advice { margin-top: 16px; padding: 12px 16px; border-left: 4px solid var(--series-pred); background: #eef4fd; border-radius: 6px; font-size: 14px; }
  .note { margin-top: 22px; font-size: 12px; color: var(--ink-3); }
</style>
</head>
<body>
<main class="wrap">
  <header>
    <h1>成都 PM2.5 预测模型测试结果展示</h1>
    <p class="sub">模型：MindSpore MLP　|　点击案例或图表，查看模型如何把输入特征转成浓度预测、空气质量等级与行动建议。</p>
  </header>

  <section class="kpis">
    <div class="kpi"><span class="label">测试集 R²</span><span class="value">__R2__</span><span class="note">越接近 1 越好</span></div>
    <div class="kpi"><span class="label">RMSE</span><span class="value">__RMSE__ <small>μg/m³</small></span><span class="note">均方根误差</span></div>
    <div class="kpi"><span class="label">MAE</span><span class="value">__MAE__ <small>μg/m³</small></span><span class="note">平均绝对误差</span></div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>测试集：真实值 vs 预测值</h2>
      <div class="legend">
        <span class="key"><span class="linekey" style="border-color:var(--series-pred)"></span>预测值</span>
        <span class="key"><span class="linekey" style="border-color:var(--series-actual)"></span>真实值</span>
      </div>
    </div>
    <div class="chart-wrap">
      <svg id="chart" viewBox="0 0 900 340" role="img" aria-label="测试集真实值与预测值折线图"></svg>
      <div id="tooltip" class="tooltip"></div>
    </div>
  </section>

  <section class="card">
    <h2>选择演示案例</h2>
    <div class="cases" id="cases"></div>
  </section>

  <section class="card">
    <div class="card-head"><h2>案例详情</h2></div>
    <div class="panel" id="panel"></div>
  </section>

  <p class="note">说明：这是简单演示，使用真实测试集历史数据回放。实际部署时需把监测站与气象数据按同样特征工程流程输入模型。模型输出为日尺度趋势参考，不能替代官方监测。</p>
</main>

<script>
const CASES = __CASES__;
const CHART = __CHART__;
const C = { predicted: "#2a78d6", actual: "#eb6834", grid: "#e1e0d9", baseline: "#c3c2b7", ink3: "#898781" };

const W = 900, H = 340, padL = 52, padR = 18, padT = 18, padB = 40;
const pw = W - padL - padR, ph = H - padT - padB;

function niceCeil(v) {
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const d = v / p;
  const n = d <= 1 ? 1 : d <= 2 ? 2 : d <= 5 ? 5 : 10;
  return n * p;
}

const n = CHART.dates.length;
const allVals = CHART.actual.concat(CHART.predicted);
const yMax = niceCeil(Math.max.apply(null, allVals) * 1.08);
const yMin = 0;
const X = i => padL + (n <= 1 ? 0 : (i / (n - 1)) * pw);
const Y = v => padT + (1 - (v - yMin) / (yMax - yMin)) * ph;

function linePath(arr) {
  return arr.map((v, i) => (i === 0 ? "M" : "L") + X(i).toFixed(1) + " " + Y(v).toFixed(1)).join(" ");
}

function buildYAxis() {
  const ticks = 5;
  let out = "";
  for (let k = 0; k <= ticks; k++) {
    const val = yMin + (k / ticks) * (yMax - yMin);
    const y = Y(val);
    out += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${C.grid}" stroke-width="1"/>`;
    out += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="${C.ink3}">${Math.round(val)}</text>`;
  }
  return out;
}

function buildXAxis() {
  const tickCount = 7;
  let out = "";
  for (let k = 0; k < tickCount; k++) {
    const i = Math.round(k * (n - 1) / (tickCount - 1));
    const x = X(i);
    const label = CHART.dates[i].slice(0, 7); // YYYY-MM
    out += `<text x="${x.toFixed(1)}" y="${H - padB + 20}" text-anchor="middle" font-size="11" fill="${C.ink3}">${label}</text>`;
  }
  return out;
}

function buildCaseDots() {
  return CASES.map(c => {
    const x = X(c.idx), y = Y(c.predicted);
    return `<circle data-case="${c.idx}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5" fill="#fcfcfb" stroke="${c.color}" stroke-width="2.5"/>`;
  }).join("");
}

function renderChart() {
  const svg = document.getElementById("chart");
  svg.innerHTML =
    buildYAxis() +
    buildXAxis() +
    `<line x1="${padL}" y1="${Y(yMin)}" x2="${W - padR}" y2="${Y(yMin)}" stroke="${C.baseline}" stroke-width="1"/>` +
    `<path d="${linePath(CHART.actual)}" fill="none" stroke="${C.actual}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>` +
    `<path d="${linePath(CHART.predicted)}" fill="none" stroke="${C.predicted}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>` +
    buildCaseDots() +
    `<line id="crosshair" x1="0" y1="${padT}" x2="0" y2="${H - padB}" stroke="${C.ink3}" stroke-width="1" stroke-dasharray="3 3" opacity="0"/>` +
    `<rect x="${padL}" y="${padT}" width="${pw}" height="${ph}" fill="transparent" style="cursor:crosshair"/>`;
}

function bindHover() {
  const svg = document.getElementById("chart");
  const tooltip = document.getElementById("tooltip");
  const crosshair = document.getElementById("crosshair");
  svg.addEventListener("mousemove", function (ev) {
    const rect = svg.getBoundingClientRect();
    const scale = rect.width / W;
    const mx = (ev.clientX - rect.left) / scale;
    if (mx < padL || mx > W - padR) { tooltip.style.display = "none"; crosshair.setAttribute("opacity", 0); return; }
    const i = Math.max(0, Math.min(n - 1, Math.round((mx - padL) / pw * (n - 1))));
    const x = X(i);
    crosshair.setAttribute("x1", x.toFixed(1));
    crosshair.setAttribute("x2", x.toFixed(1));
    crosshair.setAttribute("opacity", 0.5);
    tooltip.innerHTML =
      `<div class="t-title">${CHART.dates[i]}</div>` +
      `<div class="t-row"><span class="t-dot" style="background:${C.actual}"></span>真实 ${CHART.actual[i]}</div>` +
      `<div class="t-row"><span class="t-dot" style="background:${C.predicted}"></span>预测 ${CHART.predicted[i]}</div>`;
    tooltip.style.display = "block";
    const px = x * scale;
    const py = ev.clientY - rect.top;
    tooltip.style.left = (px > rect.width - 140 ? px - 140 : px + 14) + "px";
    tooltip.style.top = Math.max(0, py - 64) + "px";
  });
  svg.addEventListener("mouseleave", function () {
    tooltip.style.display = "none";
    crosshair.setAttribute("opacity", 0);
  });
}

function renderButtons() {
  const wrap = document.getElementById("cases");
  wrap.innerHTML = CASES.map((c, i) =>
    `<button class="case-btn" data-i="${i}">` +
      `<div class="c-name">${c.name}</div>` +
      `<div class="c-date">${c.date}</div>` +
      `<div class="c-pred"><span class="c-dot" style="background:${c.color}"></span>${c.predicted} μg/m³</div>` +
    `</button>`
  ).join("");
  wrap.querySelectorAll(".case-btn").forEach((b, i) => b.onclick = () => show(i));
}

function show(i) {
  const c = CASES[i];
  document.querySelectorAll(".case-btn").forEach((b, j) => b.classList.toggle("active", j === i));
  document.querySelectorAll("[data-case]").forEach(d => {
    d.setAttribute("r", String(d.getAttribute("data-case")) === String(c.idx) ? "7" : "5");
  });

  const maxCmp = Math.max(c.predicted, c.actual, 1);
  const pct = v => Math.max(2, Math.round(v / maxCmp * 100));

  const featRows = c.features.map(f =>
    `<tr><td class="feat-label">${f.label}</td><td>${f.value}</td></tr>`
  ).join("");

  document.getElementById("panel").innerHTML =
    `<div>` +
      `<div class="date">${c.date}</div>` +
      `<div class="hero">${c.predicted}<small> μg/m³</small></div>` +
      `<div class="badge" style="border:1px solid ${c.color}; background:${c.color}1a">` +
        `<span class="dot" style="background:${c.color}"></span>${c.level}` +
      `</div>` +
      `<div class="cmp">` +
        `<div>真实值 ${c.actual} μg/m³ ｜ 误差 ${c.error} μg/m³</div>` +
        `<div class="bars">` +
          `<div class="bar-row"><span>真实值</span><div class="bar-track"><div class="bar-fill" style="width:${pct(c.actual)}%; background:${C.actual}"></div></div><span class="bar-val">${c.actual}</span></div>` +
          `<div class="bar-row"><span>预测值</span><div class="bar-track"><div class="bar-fill" style="width:${pct(c.predicted)}%; background:${C.predicted}"></div></div><span class="bar-val">${c.predicted}</span></div>` +
        `</div>` +
      `</div>` +
    `</div>` +
    `<div>` +
      `<div class="feat"><table>${featRows}</table></div>` +
      `<div class="advice"><strong>行动建议：</strong>${c.advice}</div>` +
    `</div>`;
}

renderChart();
bindHover();
renderButtons();
show(0);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
