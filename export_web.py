"""把训练好的 MindSpore MLP 导出成一个自包含的预测网页。

网页支持两种模式：
    1. 数据范围内（以特征表实际日期为准）：查表，用该日真实观测预测，
       并给出当日实测 PM2.5 对比（完全离线）；
    2. 数据范围外（今天 ~ 未来 7 天）：调用 Open-Meteo 气象预报 API，
       用最近观测做历史特征 + 预报气象做当日特征，预测 PM2.5。

运行：
    python export_web.py

输出：
    web/predict.html   —— 双击打开；联网（可访问 api.open-meteo.com）才能用未来预测。
"""

import json
from pathlib import Path

import mindspore as ms
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
FEATURE_TABLE = BASE_DIR / "data" / "output" / "feature_table_chengdu.csv"
FEATURE_META = BASE_DIR / "data" / "output" / "feature_meta.json"
CONFIG_PATH = BASE_DIR / "config.json"
RESULT_DIR = BASE_DIR / "results"
OUT = BASE_DIR / "web" / "predict.html"

METEOS = [
    ("temperature_2m", "温度", "°C"),
    ("relative_humidity_2m", "相对湿度", "%"),
    ("precipitation", "降水量", "mm"),
    ("wind_speed_10m", "风速", "m/s"),
    ("wind_direction_10m", "风向", "°"),
    ("boundary_layer_height", "边界层高度", "m"),
    ("surface_pressure", "地表气压", "hPa"),
]
# 与训练口径一致：precipitation 用 sum，其余用 mean（见 notebook cell 7）
METEOS_KEYS = [m[0] for m in METEOS]
SUM_KEY = "precipitation"
LAT, LON = 30.66, 104.07  # 成都市中心（约天府广场）；原始数据未存坐标，此为合理近似


def numpy_forward(x_std, W1, b1, W2, b2, W3, b3):
    h1 = np.maximum(0.0, x_std @ W1.T + b1)
    h2 = np.maximum(0.0, h1 @ W2.T + b2)
    return float((h2 @ W3.T + b3)[0])


def main():
    meta = json.loads(FEATURE_META.read_text(encoding="utf-8"))
    features = meta["feature_cols"]
    target = meta["target"]

    # 模型路径与 scaler 边界统一从 config.json 读取，避免硬编码造成口径漂移。
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else {}
    ckpt_path = BASE_DIR / cfg.get("checkpoint", "model/mindspore_mlp_best_20261125-105748-427.ckpt")
    scaler_end = cfg.get("scaler_end_date", "2023-02-11")
    # 测试指标从训练结果读取，避免网页说明与 checkpoint / 结果 JSON 脱节。
    mlp_result = json.loads((RESULT_DIR / "mindspore_mlp_results.json").read_text(encoding="utf-8"))

    df = pd.read_csv(FEATURE_TABLE, parse_dates=["date_d"])
    n = len(df)
    # 固定用原训练集拟合 scaler，保证与模型训练口径一致，
    # 即使特征表后续追加了新数据也不会改变 scaler。
    train = df[df["date_d"] <= scaler_end]

    x_scaler = StandardScaler().fit(train[features].values)
    y_scaler = StandardScaler().fit(train[[target]].values)

    ckpt = ms.load_checkpoint(str(ckpt_path))
    W1 = ckpt["net.0.weight"].asnumpy()
    b1 = ckpt["net.0.bias"].asnumpy()
    W2 = ckpt["net.3.weight"].asnumpy()
    b2 = ckpt["net.3.bias"].asnumpy()
    W3 = ckpt["net.6.weight"].asnumpy()
    b3 = ckpt["net.6.bias"].asnumpy()

    dates = df["date_d"].dt.strftime("%Y-%m-%d").tolist()
    X = np.round(df[features].values, 4).tolist()
    y = np.round(df[target].values, 2).tolist()

    last_std = x_scaler.transform(np.asarray(X[-1], dtype=np.float64).reshape(1, -1))[0]
    pred = numpy_forward(last_std, W1, b1, W2, b2, W3, b3) * y_scaler.scale_[0] + y_scaler.mean_[0]
    print(f"自检：最后一天 {dates[-1]}  真实 PM2.5 = {y[-1]:.1f}   numpy 复现预测 = {pred:.2f}")
    assert len(dates) == len(X) == len(y) == n

    payload = {
        "features": features,
        "x_mean": np.round(x_scaler.mean_, 8).tolist(),
        "x_scale": np.round(x_scaler.scale_, 8).tolist(),
        "y_mean": round(float(y_scaler.mean_[0]), 8),
        "y_scale": round(float(y_scaler.scale_[0]), 8),
        "W1": np.round(W1, 6).tolist(), "b1": np.round(b1, 6).tolist(),
        "W2": np.round(W2, 6).tolist(), "b2": np.round(b2, 6).tolist(),
        "W3": np.round(W3, 6).tolist(), "b3": np.round(b3, 6).tolist(),
        "dates": dates,
        "X": X,
        "y": y,
        "meteos": METEOS,
        "meteos_keys": METEOS_KEYS,
        "sum_key": SUM_KEY,
        "lat": LAT, "lon": LON,
        "test_r2": round(mlp_result["test_metrics"]["r2"], 3),
        "test_rmse": round(mlp_result["test_metrics"]["rmse"], 1),
    }

    html = HTML_TEMPLATE.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"已生成：{OUT}  （{OUT.stat().st_size / 1024:.0f} KB）")


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>成都 PM2.5 预测 · 实际应用</title>
<style>
  :root { --blue:#2f6fed; --ink:#1f2733; --muted:#6b7684; --line:#e4e9f2; --bg:#f4f6fa; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:"Microsoft YaHei","PingFang SC",-apple-system,sans-serif;
         color:var(--ink); background:var(--bg); line-height:1.65; }
  .wrap { max-width:760px; margin:0 auto; padding:28px 16px 48px; }
  header { text-align:center; margin-bottom:22px; }
  header h1 { font-size:26px; margin:0 0 6px; }
  header .sub { color:var(--muted); font-size:14px; }
  .card { background:#fff; border:1px solid var(--line); border-radius:14px;
          padding:22px 24px; margin-bottom:18px; box-shadow:0 2px 12px rgba(30,60,120,.04); }
  .card h2 { font-size:16px; margin:0 0 16px; padding-left:10px; border-left:4px solid var(--blue); }
  .picker { display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
  input[type=date] { font-size:16px; padding:10px 12px; border:1px solid var(--line);
          border-radius:9px; background:#fbfcfe; color:var(--ink); }
  input[type=date]:focus { outline:none; border-color:var(--blue); }
  .hint { font-size:13px; color:var(--muted); margin-top:10px; }
  .status { margin-top:12px; font-size:14px; color:var(--blue); }
  .err { margin-top:12px; font-size:14px; color:#c0392b; background:#fdecea; border-radius:9px; padding:10px 12px; }
  .result .pm { font-size:42px; font-weight:700; }
  .result .pm small { font-size:16px; color:var(--muted); font-weight:400; }
  .level-badge { display:inline-block; margin-top:10px; padding:6px 16px; border-radius:999px;
                 color:#fff; font-weight:600; font-size:15px; }
  .actual { margin-top:12px; font-size:14px; color:#33404f; background:#f6f8fb;
            border-radius:10px; padding:12px 14px; }
  .actual b { color:var(--ink); }
  .advice { margin:12px 0 0; padding:12px 14px; background:#f6f8fb; border-radius:10px;
            color:#33404f; font-size:14px; }
  .meteo { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px; }
  .meteo .cell { background:#f7f9fc; border:1px solid var(--line); border-radius:9px; padding:9px 12px; }
  .meteo .cell .k { font-size:12px; color:var(--muted); }
  .meteo .cell .v { font-size:16px; font-weight:600; }
  .tag { display:inline-block; margin-left:8px; font-size:11px; padding:1px 8px; border-radius:6px;
         background:#eef3fc; color:var(--blue); vertical-align:middle; }
  .note { font-size:12.5px; color:var(--muted); background:#fff; border:1px dashed var(--line);
          border-radius:10px; padding:12px 14px; }
  .note code { background:#eef3fc; padding:1px 6px; border-radius:4px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>成都 PM2.5 浓度预测</h1>
    <div class="sub">基于 MindSpore MLP · 历史日期回放 + 未来日期气象预报预测</div>
  </header>

  <div class="card">
    <h2>选择日期</h2>
    <div class="picker">
      <input type="date" id="date" onchange="onDateChange()">
      <span class="hint" id="rangeHint"></span>
    </div>
    <div class="hint">历史日期（至 <span id="maxDate"></span>）用当日真实观测；未来日期用 Open-Meteo 气象预报。</div>
    <div class="status" id="status"></div>
    <div class="err" id="err" style="display:none"></div>
  </div>

  <div class="card result" id="result">
    <h2>预测结果</h2>
    <div class="pm">预测 <span id="pm25">--</span><small> μg/m³</small></div>
    <div><span class="level-badge" id="level">--</span></div>
    <div class="actual" id="actual"></div>
    <p class="advice" id="advice"></p>
  </div>

  <div class="card" id="meteoCard">
    <h2 id="meteoTitle">该日输入特征</h2>
    <div class="meteo" id="meteo"></div>
  </div>

  <div class="note">
    模型：<code>MindSpore MLP</code>（69 特征 → 256 → 128 → 1），测试集 R² = <span id="testR2"></span>、RMSE ≈ <span id="testRmse"></span> μg/m³。<br>
    历史数据：污染物来自 CNEMC 监测网络，气象来自 ERA5 再分析（<span id="histRange"></span>）。<br>
    未来预测：气象来自 <code>Open-Meteo</code> 预报 API；历史滞后/滑动特征沿用最近一次观测，
    时间编码按所选日期重算。
  </div>
</div>

<script>
const MODEL = __PAYLOAD__;
const IDX = new Map(MODEL.dates.map((d, i) => [d, i]));
const MIN_DATE = MODEL.dates[0];
const MAX_DATE = MODEL.dates[MODEL.dates.length - 1];
const BASE = MODEL.X[MODEL.X.length - 1];  // 最近一次观测的 69 特征，作为未来预测的历史上下文
const FORECAST_DAYS = 7;                   // 未来最多预报天数

function matvec(W, x){
  const out = new Array(W.length);
  for (let i = 0; i < W.length; i++){
    const row = W[i]; let s = 0;
    for (let j = 0; j < row.length; j++) s += row[j] * x[j];
    out[i] = s;
  }
  return out;
}
function addBias(v, b){ for (let i = 0; i < v.length; i++) v[i] += b[i]; return v; }
function relu(v){ for (let i = 0; i < v.length; i++) v[i] = v[i] > 0 ? v[i] : 0; return v; }
function forwardStd(x){
  let h1 = relu(addBias(matvec(MODEL.W1, x), MODEL.b1));
  let h2 = relu(addBias(matvec(MODEL.W2, h1), MODEL.b2));
  const y = matvec(MODEL.W3, h2)[0] + MODEL.b3[0];
  return y * MODEL.y_scale + MODEL.y_mean;
}
function standardize(raw){ return raw.map((v, i) => (v - MODEL.x_mean[i]) / MODEL.x_scale[i]); }
function clamp(v){ return Math.max(0, Math.min(500, v)); }
function round(v, d){ const m = Math.pow(10, d); return Math.round(v * m) / m; }
function colOf(name){ return MODEL.features.indexOf(name); }

function toDateStr(d){
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return y + '-' + m + '-' + day;
}
function parseDate(s){
  const p = s.split('-').map(Number);
  const y = p[0], m = p[1], d = p[2];
  const start = new Date(y, 0, 0), date = new Date(y, m - 1, d);
  const doy = Math.round((date - start) / 86400000);
  const isWeekend = (date.getDay() === 0 || date.getDay() === 6);
  return { month: m, doy: doy, isWeekend: isWeekend };
}

function levelInfo(pm){
  if (pm <= 35)  return { name:'优',   color:'#00a54f', advice:'空气质量令人满意，基本无空气污染，适合各类户外活动。' };
  if (pm <= 75)  return { name:'良',   color:'#b8860b', advice:'空气质量可接受，仅极少数异常敏感人群应减少长时间户外剧烈运动。' };
  if (pm <= 115) return { name:'轻度污染', color:'#e67e22', advice:'敏感人群（儿童、老人及心肺疾病患者）应减少户外活动，外出建议佩戴口罩。' };
  if (pm <= 150) return { name:'中度污染', color:'#d33b2f', advice:'建议减少户外活动，外出佩戴口罩，关闭朝污染一侧的窗户。' };
  if (pm <= 250) return { name:'重度污染', color:'#8e2f6b', advice:'尽量留在室内，关闭门窗，外出务必佩戴防护口罩，减少剧烈运动。' };
  return { name:'严重污染', color:'#5c1a1a', advice:'避免外出，开启空气净化设备，做好个人防护。' };
}

function showError(msg){
  const e = document.getElementById('err');
  e.textContent = msg; e.style.display = 'block';
  document.getElementById('status').textContent = '';
}
function clearError(){
  document.getElementById('err').style.display = 'none';
  document.getElementById('status').textContent = '';
}

function renderResult(pm, actual, adviceText){
  document.getElementById('pm25').textContent = pm.toFixed(1);
  const info = levelInfo(pm);
  const badge = document.getElementById('level');
  badge.textContent = '空气质量：' + info.name;
  badge.style.background = info.color;
  document.getElementById('advice').textContent = info.advice;
  document.getElementById('actual').innerHTML = adviceText;
  document.getElementById('result').style.display = 'block';
}

function renderMeteoCells(vals, tag){
  const cells = MODEL.meteos.map(([key, label, unit]) => {
    const v = vals[key];
    return '<div class="cell"><div class="k">' + label + ' (' + unit + ')</div>' +
           '<div class="v">' + (v === null || v === undefined ? '—' : round(v, 2)) + '</div></div>';
  }).join('');
  document.getElementById('meteo').innerHTML = cells;
  document.getElementById('meteoTitle').innerHTML = '该日输入特征' + (tag ? '<span class="tag">' + tag + '</span>' : '');
}

// ---------- 数据范围内：查表 ----------
function predictFromTable(dateStr){
  const i = IDX.get(dateStr);
  const x = MODEL.X[i];
  const pm = clamp(forwardStd(standardize(x)));
  const actual = MODEL.y[i];
  const err = pm - actual;
  const adviceText = '当日实测 PM2.5：<b>' + actual.toFixed(1) + '</b> μg/m³　' +
    '预测误差：<b>' + (err >= 0 ? '+' : '') + err.toFixed(1) + '</b> μg/m³';
  renderResult(pm, actual, adviceText);
  const vals = {};
  MODEL.meteos_keys.forEach(k => { vals[k] = x[colOf(k)]; });
  renderMeteoCells(vals, '真实观测');
}

// ---------- 数据范围外：Open-Meteo 预报 ----------
function buildForecastUrl(dateStr){
  const hourly = MODEL.meteos_keys.join(',');
  return 'https://api.open-meteo.com/v1/forecast'
    + '?latitude=' + MODEL.lat + '&longitude=' + MODEL.lon
    + '&hourly=' + hourly
    + '&wind_speed_unit=ms'   // 训练数据是 m/s，必须显式指定，API 默认 km/h
    + '&timezone=Asia%2FShanghai'
    + '&start_date=' + dateStr + '&end_date=' + dateStr;
}

async function fetchWeather(dateStr){
  const resp = await fetch(buildForecastUrl(dateStr));
  if (!resp.ok) throw new Error('API 返回 ' + resp.status);
  const data = await resp.json();
  const h = data && data.hourly;
  if (!h || !Array.isArray(h.time)) throw new Error('响应缺少 hourly 数据');
  const idxs = [];
  for (let i = 0; i < h.time.length; i++) if (h.time[i].slice(0, 10) === dateStr) idxs.push(i);
  if (!idxs.length) throw new Error('该日期无预报数据（可能超出预报范围）');
  const agg = {};
  for (const k of MODEL.meteos_keys){
    if (!h[k]){ agg[k] = null; continue; }   // 变量缺失 → 用最近观测兜底
    let s = 0;
    for (const i of idxs) s += h[k][i];
    agg[k] = (k === MODEL.sum_key) ? s : s / idxs.length;
  }
  return agg;
}

// 用“最近观测历史 + 预报气象 + 时间编码”构造 69 维特征
function buildForecastFeatures(meteo, dateStr){
  const x = BASE.slice();
  const set = (name, val) => { const i = colOf(name); if (i >= 0 && val !== null && isFinite(val)) x[i] = val; };
  for (const k of MODEL.meteos_keys) set(k, meteo[k]);
  if (meteo.wind_speed_10m !== null && meteo.boundary_layer_height !== null)
    set('ventilation_proxy', meteo.wind_speed_10m * meteo.boundary_layer_height / 1000);
  if (meteo.relative_humidity_2m !== null && meteo.temperature_2m !== null)
    set('humidity_temp_interaction', meteo.relative_humidity_2m * meteo.temperature_2m / 100);
  if (meteo.precipitation !== null && meteo.wind_speed_10m !== null)
    set('precip_wind_interaction', meteo.precipitation * meteo.wind_speed_10m);
  const d = parseDate(dateStr);
  set('month_sin', Math.sin(2 * Math.PI * d.month / 12));
  set('month_cos', Math.cos(2 * Math.PI * d.month / 12));
  set('doy_sin', Math.sin(2 * Math.PI * d.doy / 365));
  set('doy_cos', Math.cos(2 * Math.PI * d.doy / 365));
  set('is_weekend', d.isWeekend ? 1 : 0);
  set('is_heating_season', [11, 12, 1, 2, 3].includes(d.month) ? 1 : 0);
  return x;
}

async function predictFromForecast(dateStr){
  document.getElementById('status').textContent = '正在获取 Open-Meteo 气象预报…';
  try {
    const meteo = await fetchWeather(dateStr);
    const x = buildForecastFeatures(meteo, dateStr);
    const pm = clamp(forwardStd(standardize(x)));
    renderResult(pm, null, '该日气象来自 <b>Open-Meteo 预报</b>，历史特征沿用最近观测（' + MAX_DATE + '），无实测值可对比。');
    renderMeteoCells(meteo, '预报');
  } catch (err){
    showError('获取气象预报失败：' + err.message + '。请确认网络可访问 api.open-meteo.com（可能需要代理）。');
  }
  document.getElementById('status').textContent = '';
}

// ---------- 入口 ----------
function onDateChange(){
  clearError();
  const d = document.getElementById('date').value;
  if (!d) return;
  if (IDX.has(d)){
    predictFromTable(d);
    return;
  }
  const todayStr = toDateStr(new Date());
  if (d > MAX_DATE && d < todayStr){
    showError('该日期无可用数据：历史观测到 ' + MAX_DATE + '，气象预报从今天（' + todayStr + '）开始。');
    return;
  }
  predictFromForecast(d);
}

(function init(){
  const dateEl = document.getElementById('date');
  dateEl.min = MIN_DATE;
  const max = new Date(); max.setDate(max.getDate() + FORECAST_DAYS);
  dateEl.max = toDateStr(max);
  dateEl.value = MAX_DATE;
  document.getElementById('rangeHint').textContent = '历史 ' + MIN_DATE + ' ~ ' + MAX_DATE + '；未来可预报至 ' + dateEl.max;
  document.getElementById('maxDate').textContent = MAX_DATE;
  document.getElementById('histRange').textContent = MIN_DATE + ' ~ ' + MAX_DATE;
  document.getElementById('testR2').textContent = MODEL.test_r2.toFixed(3);
  document.getElementById('testRmse').textContent = MODEL.test_rmse.toFixed(1);
  onDateChange();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
