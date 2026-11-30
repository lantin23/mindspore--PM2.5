"""把训练好的 MindSpore MLP 导出成一个自包含的预测网页（天气预报样式）。

主界面为“未来 7 天预报卡片”，PM2.5 作为预报数值中的一项，与温度/风速/湿度/降水并列；
下方提供历史日期回放（查表，含当日实测对比）。

数据来源：
    - 未来 7 天：Open-Meteo 气象预报 API（api.open-meteo.com，浏览器需可访问；
      不可达时自动降级展示“最近 7 天历史”）；
    - 历史日期：内置特征表查表（完全离线）。

运行：
    python export_web.py

输出：
    web/predict.html
"""

import json
from pathlib import Path

import mindspore as ms
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from mindspore_mlp import select_features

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
METEOS_KEYS = [m[0] for m in METEOS]
SUM_KEY = "precipitation"
LAT, LON = 30.66, 104.07


def numpy_forward(x_std, W1, b1, W2, b2, W3, b3):
    h1 = np.maximum(0.0, x_std @ W1.T + b1)
    h2 = np.maximum(0.0, h1 @ W2.T + b2)
    return float((h2 @ W3.T + b3)[0])


def main():
    meta = json.loads(FEATURE_META.read_text(encoding="utf-8"))
    features = select_features(meta["feature_cols"])
    target = meta["target"]

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else {}
    ckpt_path = BASE_DIR / cfg.get("checkpoint", "model/mindspore_mlp_best20261130-152503-969.ckpt")
    scaler_end = cfg.get("scaler_end_date", "2023-02-11")
    mlp_result = json.loads((RESULT_DIR / "mindspore_mlp_results.json").read_text(encoding="utf-8"))

    df = pd.read_csv(FEATURE_TABLE, parse_dates=["date_d"])
    n = len(df)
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
<title>成都 PM2.5 空气质量预报</title>
<style>
  :root { --blue:#2f6fed; --ink:#1f2733; --muted:#6b7684; --line:#e4e9f2; --bg:#f4f6fa;
           --sky-sunny:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxMjAwIiBoZWlnaHQ9IjgwMCIgdmlld0JveD0iMCAwIDEyMDAgODAwIj48ZGVmcz48bGluZWFyR3JhZGllbnQgaWQ9InNreSIgeDE9IjAiIHkxPSIwIiB4Mj0iMCIgeTI9IjEiPjxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iI2NmZThmZiIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2VhZjZmZiIvPjwvbGluZWFyR3JhZGllbnQ+PHJhZGlhbEdyYWRpZW50IGlkPSJzdW4iPjxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iI2ZmZjZjOCIgc3RvcC1vcGFjaXR5PSIwLjk1Ii8+PHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjZmZlOWE4IiBzdG9wLW9wYWNpdHk9IjAiLz48L3JhZGlhbEdyYWRpZW50PjwvZGVmcz48cmVjdCB3aWR0aD0iMTIwMCIgaGVpZ2h0PSI4MDAiIGZpbGw9InVybCgjc2t5KSIvPjxjaXJjbGUgY3g9IjEwMTAiIGN5PSIxMTAiIHI9IjE1MCIgZmlsbD0idXJsKCNzdW4pIi8+PGNpcmNsZSBjeD0iMTAxMCIgY3k9IjExMCIgcj0iNDgiIGZpbGw9IiNmZmYzYzQiIG9wYWNpdHk9IjAuOSIvPjxnIGZpbGw9IiNmZmZmZmYiPjxnIG9wYWNpdHk9IjAuMjgiPjxlbGxpcHNlIGN4PSIxNzAiIGN5PSIxNTAiIHJ4PSIxMjciIHJ5PSIzNSIvPjxjaXJjbGUgY3g9IjExOSIgY3k9IjEyOCIgcj0iNDYiLz48Y2lyY2xlIGN4PSIxNzAiIGN5PSIxMTEiIHI9IjYxIi8+PGNpcmNsZSBjeD0iMjI1IiBjeT0iMTM0IiByPSI0MiIvPjwvZz48L2c+PC9zdmc+"); --sky-cloudy:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxMjAwIiBoZWlnaHQ9IjgwMCIgdmlld0JveD0iMCAwIDEyMDAgODAwIj48ZGVmcz48bGluZWFyR3JhZGllbnQgaWQ9InNreSIgeDE9IjAiIHkxPSIwIiB4Mj0iMCIgeTI9IjEiPjxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iI2Q2ZTRmMCIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2YwZjVmYSIvPjwvbGluZWFyR3JhZGllbnQ+PHJhZGlhbEdyYWRpZW50IGlkPSJzdW4iPjxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iI2ZmZjZjOCIgc3RvcC1vcGFjaXR5PSIwLjk1Ii8+PHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjZmZlOWE4IiBzdG9wLW9wYWNpdHk9IjAiLz48L3JhZGlhbEdyYWRpZW50PjwvZGVmcz48cmVjdCB3aWR0aD0iMTIwMCIgaGVpZ2h0PSI4MDAiIGZpbGw9InVybCgjc2t5KSIvPjxjaXJjbGUgY3g9IjEwMTAiIGN5PSIxMTAiIHI9IjE1MCIgZmlsbD0idXJsKCNzdW4pIi8+PGNpcmNsZSBjeD0iMTAxMCIgY3k9IjExMCIgcj0iNDgiIGZpbGw9IiNmZmYzYzQiIG9wYWNpdHk9IjAuOSIvPjxnIGZpbGw9IiNmZmZmZmYiPjxnIG9wYWNpdHk9IjAuNTUiPjxlbGxpcHNlIGN4PSIxODAiIGN5PSIxNTAiIHJ4PSIyMDIiIHJ5PSI1NiIvPjxjaXJjbGUgY3g9Ijk5IiBjeT0iMTE2IiByPSI3NCIvPjxjaXJjbGUgY3g9IjE4MCIgY3k9Ijg5IiByPSI5NyIvPjxjaXJjbGUgY3g9IjI2NyIgY3k9IjEyNSIgcj0iNjciLz48L2c+PGcgb3BhY2l0eT0iMC40NSI+PGVsbGlwc2UgY3g9IjcwMCIgY3k9IjIzMCIgcng9IjE3MiIgcnk9IjQ4Ii8+PGNpcmNsZSBjeD0iNjMxIiBjeT0iMjAxIiByPSI2MyIvPjxjaXJjbGUgY3g9IjcwMCIgY3k9IjE3OCIgcj0iODIiLz48Y2lyY2xlIGN4PSI3NzQiIGN5PSIyMDkiIHI9IjU3Ii8+PC9nPjwvZz48L3N2Zz4=");
           --sky-rain:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxMjAwIiBoZWlnaHQ9IjgwMCIgdmlld0JveD0iMCAwIDEyMDAgODAwIj48ZGVmcz48bGluZWFyR3JhZGllbnQgaWQ9InNreSIgeDE9IjAiIHkxPSIwIiB4Mj0iMCIgeTI9IjEiPjxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iI2I5YzlkNiIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2RjZTdlZSIvPjwvbGluZWFyR3JhZGllbnQ+PHJhZGlhbEdyYWRpZW50IGlkPSJzdW4iPjxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iI2ZmZjZjOCIgc3RvcC1vcGFjaXR5PSIwLjk1Ii8+PHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjZmZlOWE4IiBzdG9wLW9wYWNpdHk9IjAiLz48L3JhZGlhbEdyYWRpZW50PjwvZGVmcz48cmVjdCB3aWR0aD0iMTIwMCIgaGVpZ2h0PSI4MDAiIGZpbGw9InVybCgjc2t5KSIvPjxnIGZpbGw9IiNmZmZmZmYiPjxnIG9wYWNpdHk9IjAuNzIiPjxlbGxpcHNlIGN4PSIyMjAiIGN5PSIxNTAiIHJ4PSIyNDciIHJ5PSI2OSIvPjxjaXJjbGUgY3g9IjEyMSIgY3k9IjEwOCIgcj0iOTAiLz48Y2lyY2xlIGN4PSIyMjAiIGN5PSI3NSIgcj0iMTE4Ii8+PGNpcmNsZSBjeD0iMzI3IiBjeT0iMTIwIiByPSI4MiIvPjwvZz48ZyBvcGFjaXR5PSIwLjYyIj48ZWxsaXBzZSBjeD0iNzIwIiBjeT0iMjEwIiByeD0iMjI1IiByeT0iNjMiLz48Y2lyY2xlIGN4PSI2MzAiIGN5PSIxNzIiIHI9IjgyIi8+PGNpcmNsZSBjeD0iNzIwIiBjeT0iMTQyIiByPSIxMDgiLz48Y2lyY2xlIGN4PSI4MTciIGN5PSIxODMiIHI9Ijc1Ii8+PC9nPjwvZz48ZyBzdHJva2U9IiM4N2E2YmQiIHN0cm9rZS13aWR0aD0iMyIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBvcGFjaXR5PSIwLjM1Ij48bGluZSB4MT0iMTIwIiB5MT0iMzYwIiB4Mj0iOTgiIHkyPSI0MDIiLz48bGluZSB4MT0iMTkwIiB5MT0iMzQ1IiB4Mj0iMTY4IiB5Mj0iMzg3Ii8+PGxpbmUgeDE9IjI2MCIgeTE9IjM3MCIgeDI9IjIzOCIgeTI9IjQxMiIvPjxsaW5lIHgxPSI5MDAiIHkxPSI0MjAiIHgyPSI4NzgiIHkyPSI0NjIiLz48bGluZSB4MT0iOTgwIiB5MT0iNDA1IiB4Mj0iOTU4IiB5Mj0iNDQ3Ii8+PGxpbmUgeDE9IjEwNTAiIHkxPSI0MzAiIHgyPSIxMDI4IiB5Mj0iNDcyIi8+PC9nPjwvc3ZnPg=="); --sky-heavy:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxMjAwIiBoZWlnaHQ9IjgwMCIgdmlld0JveD0iMCAwIDEyMDAgODAwIj48ZGVmcz48bGluZWFyR3JhZGllbnQgaWQ9InNreSIgeDE9IjAiIHkxPSIwIiB4Mj0iMCIgeTI9IjEiPjxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iIzlmYjNjMiIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2M5ZDZkZiIvPjwvbGluZWFyR3JhZGllbnQ+PHJhZGlhbEdyYWRpZW50IGlkPSJzdW4iPjxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iI2ZmZjZjOCIgc3RvcC1vcGFjaXR5PSIwLjk1Ii8+PHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjZmZlOWE4IiBzdG9wLW9wYWNpdHk9IjAiLz48L3JhZGlhbEdyYWRpZW50PjwvZGVmcz48cmVjdCB3aWR0aD0iMTIwMCIgaGVpZ2h0PSI4MDAiIGZpbGw9InVybCgjc2t5KSIvPjxnIGZpbGw9IiNmZmZmZmYiPjxnIG9wYWNpdHk9IjAuODYiPjxlbGxpcHNlIGN4PSIyMzAiIGN5PSIxNDAiIHJ4PSIyODUiIHJ5PSI3OSIvPjxjaXJjbGUgY3g9IjExNiIgY3k9IjkyIiByPSIxMDQiLz48Y2lyY2xlIGN4PSIyMzAiIGN5PSI1NCIgcj0iMTM2Ii8+PGNpcmNsZSBjeD0iMzUzIiBjeT0iMTA1IiByPSI5NSIvPjwvZz48ZyBvcGFjaXR5PSIwLjgiPjxlbGxpcHNlIGN4PSI3MzAiIGN5PSIxOTAiIHJ4PSIyNjIiIHJ5PSI3MyIvPjxjaXJjbGUgY3g9IjYyNSIgY3k9IjE0NiIgcj0iOTYiLz48Y2lyY2xlIGN4PSI3MzAiIGN5PSIxMTEiIHI9IjEyNiIvPjxjaXJjbGUgY3g9Ijg0MyIgY3k9IjE1OCIgcj0iODciLz48L2c+PGcgb3BhY2l0eT0iMC43Ij48ZWxsaXBzZSBjeD0iMTA3MCIgY3k9IjI1MCIgcng9IjIxMCIgcnk9IjU4Ii8+PGNpcmNsZSBjeD0iOTg2IiBjeT0iMjE1IiByPSI3NyIvPjxjaXJjbGUgY3g9IjEwNzAiIGN5PSIxODciIHI9IjEwMCIvPjxjaXJjbGUgY3g9IjExNjEiIGN5PSIyMjQiIHI9IjcwIi8+PC9nPjwvZz48ZyBzdHJva2U9IiM4N2E2YmQiIHN0cm9rZS13aWR0aD0iMyIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBvcGFjaXR5PSIwLjM1Ij48bGluZSB4MT0iMTAwIiB5MT0iMzUwIiB4Mj0iNzgiIHkyPSIzOTIiLz48bGluZSB4MT0iMTcwIiB5MT0iMzc1IiB4Mj0iMTQ4IiB5Mj0iNDE3Ii8+PGxpbmUgeDE9IjI0MCIgeTE9IjQwMCIgeDI9IjIxOCIgeTI9IjQ0MiIvPjxsaW5lIHgxPSIzMTAiIHkxPSIzNTAiIHgyPSIyODgiIHkyPSIzOTIiLz48bGluZSB4MT0iMzgwIiB5MT0iMzc1IiB4Mj0iMzU4IiB5Mj0iNDE3Ii8+PGxpbmUgeDE9IjQ1MCIgeTE9IjQwMCIgeDI9IjQyOCIgeTI9IjQ0MiIvPjxsaW5lIHgxPSI1MjAiIHkxPSIzNTAiIHgyPSI0OTgiIHkyPSIzOTIiLz48bGluZSB4MT0iNTkwIiB5MT0iMzc1IiB4Mj0iNTY4IiB5Mj0iNDE3Ii8+PGxpbmUgeDE9IjY2MCIgeTE9IjQwMCIgeDI9IjYzOCIgeTI9IjQ0MiIvPjxsaW5lIHgxPSI3MzAiIHkxPSIzNTAiIHgyPSI3MDgiIHkyPSIzOTIiLz48bGluZSB4MT0iODAwIiB5MT0iMzc1IiB4Mj0iNzc4IiB5Mj0iNDE3Ii8+PGxpbmUgeDE9Ijg3MCIgeTE9IjQwMCIgeDI9Ijg0OCIgeTI9IjQ0MiIvPjxsaW5lIHgxPSI5NDAiIHkxPSIzNTAiIHgyPSI5MTgiIHkyPSIzOTIiLz48L2c+PC9zdmc+");
           --sky:var(--sky-sunny); }
  * { box-sizing:border-box; }
  body { margin:0; font-family:"Microsoft YaHei","PingFang SC",-apple-system,sans-serif;
         color:var(--ink); line-height:1.6;
         background:var(--sky) center center / cover fixed no-repeat, var(--bg); }
  .wrap { max-width:920px; margin:0 auto; padding:24px 16px 40px; }
  header { text-align:center; margin-bottom:20px; padding:14px 12px;
           background:rgba(255,255,255,.42); border:1px solid rgba(255,255,255,.68);
           border-radius:16px; backdrop-filter:blur(4px); }
  header h1 { font-size:24px; margin:0 0 4px; }
  header .sub { color:var(--muted); font-size:13px; }
  .section { background:rgba(255,255,255,.55); border:1px solid rgba(255,255,255,.78); border-radius:14px;
             padding:18px 20px; margin-bottom:16px; box-shadow:0 2px 12px rgba(30,60,120,.08); }
  .section h2 { font-size:15px; margin:0 0 14px; padding-left:9px; border-left:4px solid var(--blue); }

  /* 预报卡片 */
  .grid { display:flex; gap:10px; overflow-x:auto; padding-bottom:6px; }
  .fc { flex:0 0 auto; width:112px; border:1px solid rgba(255,255,255,.72); border-radius:12px;
        padding:12px 6px; text-align:center; background:rgba(255,255,255,.48); }
  .fc .day { font-size:14px; font-weight:600; }
  .fc .date { font-size:11px; color:var(--muted); }
  .fc .pm { font-size:26px; font-weight:700; margin:10px 0 4px; line-height:1; }
  .fc .pm small { font-size:11px; font-weight:400; color:var(--muted); }
  .fc .lvl { display:inline-block; font-size:11px; color:#fff; padding:2px 10px; border-radius:999px; }
  .fc .meta { font-size:11px; color:var(--muted); margin-top:10px; text-align:left;
              border-top:1px dashed var(--line); padding-top:8px; line-height:1.9; }
  .fc .meta b { color:var(--ink); font-weight:500; }
  .fc .act { font-size:11px; color:var(--muted); margin-top:2px; }

  /* 状态 / 错误 */
  .status { margin-top:10px; font-size:13px; color:var(--blue); }
  .err { margin-top:10px; font-size:13px; color:#c0392b; background:#fdecea;
         border-radius:9px; padding:10px 12px; }
  .banner { margin-top:10px; font-size:12px; color:#8a6d1a; background:#fdf6e3;
            border-radius:9px; padding:8px 12px; }

  /* 历史回放 */
  .picker { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
  input[type=date] { font-size:15px; padding:9px 12px; border:1px solid rgba(255,255,255,.75);
          border-radius:9px; background:rgba(255,255,255,.55); color:var(--ink); }
  input[type=date]:focus { outline:none; border-color:var(--blue); }
  .detail { display:none; margin-top:16px; }
  .detail .head { display:flex; align-items:baseline; gap:12px; flex-wrap:wrap; }
  .detail .big { font-size:36px; font-weight:700; }
  .detail .big small { font-size:14px; color:var(--muted); font-weight:400; }
  .detail .badge { display:inline-block; padding:5px 14px; border-radius:999px; color:#fff;
                   font-weight:600; font-size:13px; }
  .detail .advice { margin:10px 0; padding:11px 13px; background:rgba(255,255,255,.45); border-radius:9px;
                    font-size:13px; color:#33404f; }
  .detail .meteo { display:grid; grid-template-columns:repeat(auto-fill,minmax(130px,1fr)); gap:8px; }
  .detail .meteo .cell { background:rgba(255,255,255,.50); border:1px solid rgba(255,255,255,.72); border-radius:8px; padding:7px 10px; }
  .detail .meteo .k { font-size:11px; color:var(--muted); }
  .detail .meteo .v { font-size:14px; font-weight:600; }

  .note { font-size:12px; color:var(--muted); line-height:1.8; }
  .note code { background:rgba(255,255,255,.60); padding:1px 6px; border-radius:4px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>成都 · 空气质量预报</h1>
    <div class="sub">基于 MindSpore MLP · 未来 7 天 PM2.5 预测</div>
  </header>

  <div class="section">
    <h2>未来 7 天预报</h2>
    <div class="grid" id="grid"></div>
    <div class="detail" id="forecastDetail" style="margin-top:14px"></div>
    <div class="status" id="status">正在获取气象预报…</div>
    <div class="banner" id="banner" style="display:none"></div>
    <div class="err" id="err" style="display:none"></div>
  </div>

  <div class="section">
    <h2>历史回放</h2>
    <div class="picker">
      <input type="date" id="date" onchange="onDateChange()">
      <span style="font-size:13px;color:var(--muted)" id="rangeHint"></span>
    </div>
    <div class="detail" id="detail"></div>
  </div>

  <div class="note">
    模型：<code>MindSpore MLP</code>（60 特征 → 128 → 64 → 1），测试集 R² = <span id="testR2"></span>、RMSE ≈ <span id="testRmse"></span> μg/m³。<br>
    历史数据：污染物来自 CNEMC 监测网络，气象来自 ERA5 再分析（<span id="histRange"></span>）。<br>
    未来预报：气象来自 <code>Open-Meteo</code> 预报 API；PM2.5 为模型预测值，历史滞后特征沿用最近观测，
    预报值存在不确定性，仅供出行参考。
  </div>
</div>

<script>
const MODEL = __PAYLOAD__;
const IDX = new Map(MODEL.dates.map((d, i) => [d, i]));
const MIN_DATE = MODEL.dates[0];
const MAX_DATE = MODEL.dates[MODEL.dates.length - 1];
const BASE = MODEL.X[MODEL.X.length - 1];
const FORECAST_DAYS = 7;
const WEATHER_SKIES = {
  sunny: getComputedStyle(document.documentElement).getPropertyValue('--sky-sunny').trim(),
  cloudy: getComputedStyle(document.documentElement).getPropertyValue('--sky-cloudy').trim(),
  rain: getComputedStyle(document.documentElement).getPropertyValue('--sky-rain').trim(),
  heavy: getComputedStyle(document.documentElement).getPropertyValue('--sky-heavy').trim(),
};
function setWeatherBackground(prec){
  const p = (prec === null || prec === undefined || isNaN(prec)) ? 0 : Number(prec);
  let mode = 'sunny';
  if (p > 10) mode = 'heavy';
  else if (p > 2) mode = 'rain';
  else if (p > 0) mode = 'cloudy';
  document.body.style.setProperty('--sky', WEATHER_SKIES[mode]);
}
const WEEK = ['周日','周一','周二','周三','周四','周五','周六'];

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
function dayLabel(dateStr){
  const today = toDateStr(new Date());
  const tmr = toDateStr(new Date(Date.now() + 86400000));
  if (dateStr === today) return '今天';
  if (dateStr === tmr) return '明天';
  return WEEK[new Date(dateStr + 'T00:00:00').getDay()];
}

function levelInfo(pm){
  if (pm <= 35)  return { name:'优',   color:'#00a54f' };
  if (pm <= 75)  return { name:'良',   color:'#c9a227' };
  if (pm <= 115) return { name:'轻度污染', color:'#e67e22' };
  if (pm <= 150) return { name:'中度污染', color:'#d33b2f' };
  if (pm <= 250) return { name:'重度污染', color:'#8e2f6b' };
  return { name:'严重污染', color:'#5c1a1a' };
}
function adviceOf(pm){
  if (pm <= 35)  return '空气质量令人满意，适合各类户外活动。';
  if (pm <= 75)  return '空气质量可接受，敏感人群减少长时间户外剧烈运动。';
  if (pm <= 115) return '敏感人群（儿童、老人及心肺疾病患者）减少户外活动，外出佩戴口罩。';
  if (pm <= 150) return '建议减少户外活动，外出佩戴口罩。';
  if (pm <= 250) return '尽量留在室内，关闭门窗，外出务必佩戴防护口罩。';
  return '避免外出，开启空气净化设备，做好个人防护。';
}

function adviceSmart(pm, temp, precip, wind, hum){
  const p = (precip === null || precip === undefined || isNaN(precip)) ? 0 : Number(precip);
  const t = (temp === null || temp === undefined || isNaN(temp)) ? null : Number(temp);
  const w = (wind === null || wind === undefined || isNaN(wind)) ? null : Number(wind);
  const h = (hum === null || hum === undefined || isNaN(hum)) ? null : Number(hum);
  const parts = [];
  if (pm <= 35) parts.push('空气质量优，适合户外活动');
  else if (pm <= 75) parts.push('空气质量良，敏感人群减少长时间剧烈运动');
  else if (pm <= 115) parts.push('轻度污染，敏感人群减少外出并佩戴口罩');
  else if (pm <= 150) parts.push('中度污染，建议减少户外活动，外出戴口罩');
  else if (pm <= 250) parts.push('重度污染，尽量留在室内并关闭门窗');
  else parts.push('严重污染，避免外出并开启空气净化设备');
  if (p > 10) parts.push('大雨，尽量不外出，注意路面积水');
  else if (p > 2) parts.push('有雨，出门带伞并穿防滑鞋');
  else if (p > 0) parts.push('零星降水，建议随身带伞');
  else parts.push('无降水');
  if (t !== null) {
    if (t <= 0) parts.push('气温极低，注意防寒保暖');
    else if (t <= 10) parts.push('气温偏低，出门添衣');
    else if (t <= 28) parts.push('气温舒适');
    else if (t <= 35) parts.push('天气偏热，注意补水防晒');
    else parts.push('高温天气，避免午后户外活动');
  }
  if (w !== null) {
    if (w >= 8) parts.push('风力较大，注意防风并远离高空坠物');
    else if (w >= 5) parts.push('风力较强，骑车注意安全');
  }
  if (h !== null && t !== null && t >= 28 && h >= 75) parts.push('湿度较高，体感闷热');
  return parts.join('；') + '。';
}

// ---- 渲染一张卡片 ----
function cardHtml(o, onclickStr){
  const info = levelInfo(o.pm);
  const temp = (o.tmax !== null && o.tmin !== null)
    ? Math.round(o.tmax) + '°/' + Math.round(o.tmin) + '°'
    : (o.temp !== null ? Math.round(o.temp) + '°' : '—');
  const wind = o.wind !== null && o.wind !== undefined ? o.wind.toFixed(1) : '—';
  const hum  = o.hum  !== null && o.hum  !== undefined ? Math.round(o.hum) : '—';
  const prec = o.prec !== null && o.prec !== undefined ? o.prec.toFixed(1) : '—';
  const clickAttr = onclickStr ? ' onclick="' + onclickStr + '" style="cursor:pointer"' : '';
  return '<div class="fc"' + clickAttr + '>'
    + '<div class="day">' + o.label + '</div>'
    + '<div class="date">' + o.date.slice(5) + '</div>'
    + '<div class="pm" style="color:' + info.color + '">' + Math.round(o.pm) + '<small> μg</small></div>'
    + '<div class="lvl" style="background:' + info.color + '">' + info.name + '</div>'
    + '<div class="meta">'
    + '<div><b>温度</b> ' + temp + '</div>'
    + '<div><b>风速</b> ' + wind + ' m/s</div>'
    + '<div><b>湿度</b> ' + hum + ' %</div>'
    + '<div><b>降水</b> ' + prec + ' mm</div>'
    + (o.actual !== null && o.actual !== undefined ? '<div class="act">实测 ' + o.actual.toFixed(0) + '</div>' : '')
    + '</div></div>';
}

// ---- 未来 7 天：Open-Meteo 预报 ----
async function fetchForecast7(){
  const today = new Date();
  const start = toDateStr(today);
  const end = toDateStr(new Date(today.getTime() + (FORECAST_DAYS - 1) * 86400000));
  const url = 'https://api.open-meteo.com/v1/forecast'
    + '?latitude=' + MODEL.lat + '&longitude=' + MODEL.lon
    + '&hourly=' + MODEL.meteos_keys.join(',')
    + '&wind_speed_unit=ms'
    + '&timezone=Asia%2FShanghai'
    + '&start_date=' + start + '&end_date=' + end;
  const resp = await fetch(url);
  if (!resp.ok) throw new Error('API 返回 ' + resp.status);
  const data = await resp.json();
  const h = data && data.hourly;
  if (!h || !Array.isArray(h.time)) throw new Error('响应缺少 hourly 数据');
  const days = [];
  for (let d = 0; d < FORECAST_DAYS; d++){
    const dateStr = toDateStr(new Date(today.getTime() + d * 86400000));
    const idxs = [];
    for (let i = 0; i < h.time.length; i++) if (h.time[i].slice(0, 10) === dateStr) idxs.push(i);
    if (!idxs.length) continue;
    const meteo = {};
    for (const k of MODEL.meteos_keys){
      if (!h[k]){ meteo[k] = null; continue; }
      let s = 0; for (const i of idxs) s += h[k][i];
      meteo[k] = (k === MODEL.sum_key) ? s : s / idxs.length;
    }
    let tmax = null, tmin = null;
    if (h.temperature_2m){
      const ts = idxs.map(i => h.temperature_2m[i]);
      tmax = Math.max.apply(null, ts); tmin = Math.min.apply(null, ts);
    }
    days.push({ date: dateStr, meteo: meteo, tmax: tmax, tmin: tmin });
  }
  if (!days.length) throw new Error('无预报数据');
  return days;
}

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

let forecastDays = [];
function renderForecast(days){
  forecastDays = days;
  setWeatherBackground(days.length ? days[0].meteo.precipitation : 0);
  const html = days.map((d, idx) => {
    const pm = clamp(forwardStd(standardize(buildForecastFeatures(d.meteo, d.date))));
    return cardHtml({
      label: dayLabel(d.date), date: d.date, pm: pm,
      tmax: d.tmax, tmin: d.tmin, temp: d.meteo.temperature_2m,
      wind: d.meteo.wind_speed_10m, hum: d.meteo.relative_humidity_2m,
      prec: d.meteo.precipitation, actual: null,
    }, 'showForecastDetail(' + idx + ')');
  }).join('');
  document.getElementById('grid').innerHTML = html;
}

function showForecastDetail(idx){
  const d = forecastDays[idx];
  if (!d) return;
  setWeatherBackground(d.meteo.precipitation);
  const pm = clamp(forwardStd(standardize(buildForecastFeatures(d.meteo, d.date))));
  const info = levelInfo(pm);
  let meteoHtml = '';
  MODEL.meteos.forEach(([key, label, unit]) => {
    const v = d.meteo[key];
    meteoHtml += '<div class="cell"><div class="k">' + label + ' (' + unit + ')</div>'
      + '<div class="v">' + (v == null ? '—' : round(v, 2)) + '</div></div>';
  });
  const el = document.getElementById('forecastDetail');
  el.innerHTML = '<div class="head">'
    + '<div class="big">' + pm.toFixed(1) + '<small> μg/m³</small></div>'
    + '<div class="badge" style="background:' + info.color + '">' + info.name + '</div>'
    + '</div>'
    + '<div class="advice">' + adviceSmart(pm, d.meteo.temperature_2m, d.meteo.precipitation, d.meteo.wind_speed_10m, d.meteo.relative_humidity_2m) + '</div>'
    + '<div style="font-size:13px;color:var(--muted);margin-bottom:10px">'
    + '该日气象来自 <b>Open-Meteo 预报</b>，历史特征沿用最近观测，无实测值可对比。</div>'
    + '<div class="meteo">' + meteoHtml + '</div>';
  el.style.display = 'block';
}

// ---- 降级：最近 7 天历史 ----
function renderHistoryFallback(){
  const html = [];
  for (let i = MODEL.dates.length - 7; i < MODEL.dates.length; i++){
    const x = MODEL.X[i];
    const pm = clamp(forwardStd(standardize(x)));
    html.push(cardHtml({
      label: dayLabel(MODEL.dates[i]), date: MODEL.dates[i], pm: pm,
      temp: x[colOf('temperature_2m')], tmax: null, tmin: null,
      wind: x[colOf('wind_speed_10m')], hum: x[colOf('relative_humidity_2m')],
      prec: x[colOf('precipitation')], actual: MODEL.y[i],
    }));
  }
  setWeatherBackground(MODEL.X[MODEL.dates.length - 1][colOf('precipitation')]);
  document.getElementById('grid').innerHTML = html.join('');
}

// ---- 历史回放（单日详情） ----
function onDateChange(){
  const d = document.getElementById('date').value;
  const i = IDX.get(d);
  const detail = document.getElementById('detail');
  if (i === undefined){ detail.style.display = 'none'; return; }
  const x = MODEL.X[i];
  setWeatherBackground(x[colOf('precipitation')]);
  const pm = clamp(forwardStd(standardize(x)));
  const actual = MODEL.y[i];
  const info = levelInfo(pm);
  const err = pm - actual;
  let meteoHtml = '';
  MODEL.meteos.forEach(([key, label, unit]) => {
    meteoHtml += '<div class="cell"><div class="k">' + label + ' (' + unit + ')</div>'
      + '<div class="v">' + round(x[colOf(key)], 2) + '</div></div>';
  });
  detail.innerHTML = '<div class="head">'
    + '<div class="big">' + pm.toFixed(1) + '<small> μg/m³</small></div>'
    + '<div class="badge" style="background:' + info.color + '">' + info.name + '</div>'
    + '</div>'
    + '<div class="advice">' + adviceSmart(pm, x[colOf('temperature_2m')], x[colOf('precipitation')], x[colOf('wind_speed_10m')], x[colOf('relative_humidity_2m')]) + '</div>'
    + '<div style="font-size:13px;color:var(--muted);margin-bottom:10px">'
    + '当日实测 PM2.5：<b>' + actual.toFixed(1) + '</b> μg/m³　预测误差：<b>'
    + (err >= 0 ? '+' : '') + err.toFixed(1) + '</b> μg/m³</div>'
    + '<div class="meteo">' + meteoHtml + '</div>';
  detail.style.display = 'block';
}

// ---- 入口 ----
(async function init(){
  document.getElementById('histRange').textContent = MIN_DATE + ' ~ ' + MAX_DATE;
  document.getElementById('testR2').textContent = MODEL.test_r2.toFixed(3);
  document.getElementById('testRmse').textContent = MODEL.test_rmse.toFixed(1);
  const dateEl = document.getElementById('date');
  dateEl.min = MIN_DATE; dateEl.max = MAX_DATE; dateEl.value = MAX_DATE;
  document.getElementById('rangeHint').textContent = '可选 ' + MIN_DATE + ' ~ ' + MAX_DATE;

  try {
    const days = await fetchForecast7();
    renderForecast(days);
    document.getElementById('status').textContent = '';
  } catch (e) {
    document.getElementById('status').textContent = '';
    document.getElementById('banner').style.display = 'block';
    document.getElementById('banner').textContent =
      '未来预报 API 不可达（' + e.message + '），已降级展示最近 7 天历史数据。';
    renderHistoryFallback();
  }
  onDateChange();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
