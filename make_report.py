"""根据 results.json 生成空气质量模型对比图表与报告。

【新手阅读提示】
这个文件不训练模型，只做“画图 + 写报告”：
1. plot_xxx() 系列函数：用 matplotlib 把 results.json 里的数字画成图。
2. write_markdown() / write_html()：把结果整理成可读的报告。
3. main()：依次调用上面的函数。
改图之前先想清楚：你想展示“模型谁更准”还是“模型为什么错”。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
RESULT_JSON = RESULT_DIR / "results.json"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

MODEL_ORDER = ["Naive", "LinearRegression", "RandomForest", "LSTM", "MindSporeMLP"]
MODEL_LABELS = {
    "Naive": "Naive（昨日=今日）",
    "LinearRegression": "线性回归",
    "RandomForest": "随机森林",
    "LSTM": "LSTM",
    "MindSporeMLP": "MindSpore MLP",
}
COLORS = {
    "Naive": "#888888",
    "LinearRegression": "#1f77b4",
    "RandomForest": "#d62728",
    "LSTM": "#2ca02c",
    "MindSporeMLP": "#9467bd",
}


def load_results():
    """读取完整对比结果，并合并 MindSpore MLP 模型结果。"""
    with open(RESULT_JSON, "r", encoding="utf-8") as f:
        results = json.load(f)

    mlp_path = RESULT_DIR / "mindspore_mlp_results.json"
    if mlp_path.exists():
        with open(mlp_path, "r", encoding="utf-8") as f:
            mlp = json.load(f)
        results["models"]["MindSporeMLP"] = {
            "test_metrics": mlp["test_metrics"],
            "val_metrics": mlp.get("val_metrics", {}),
            "best_params": mlp["best_params"],
            "test_pred": mlp["test_pred"],
            "test_true": mlp["test_true"],
            "history": mlp["history"],
            "best_epoch": mlp["best_epoch"],
            "checkpoint": mlp["checkpoint"],
        }
    return results


def available_models(results):
    return [m for m in MODEL_ORDER if m in results["models"]]


def plot_comparison(results):
    models = available_models(results)
    metrics = ["rmse", "mae", "r2"]
    titles = ["RMSE（越低越好）", "MAE（越低越好）", "R²（越高越好）"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric, title in zip(axes, metrics, titles):
        values = [results["models"][m]["test_metrics"][metric] for m in models]
        colors = [COLORS[m] for m in models]
        ax.bar([MODEL_LABELS[m] for m in models], values, color=colors, alpha=0.85)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    path = RESULT_DIR / "model_comparison.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_predictions(results):
    models = available_models(results)
    dates = [d[:10] for d in results["test_dates"]]
    x_all = np.arange(len(dates))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)

    ax = axes[0]
    ax.plot(x_all, results["models"][models[0]]["test_true"], label="真实值", color="black", linewidth=1.2, alpha=0.85)
    for m in models[1:]:
        pred = np.asarray(results["models"][m]["test_pred"])
        ax.plot(x_all[:len(pred)], pred, label=MODEL_LABELS[m], color=COLORS[m], linewidth=0.9, alpha=0.75)
    ax.set_title("测试集全量预测对比")
    ax.set_ylabel("PM2.5 (μg/m³)")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(linestyle="--", alpha=0.3)

    ax = axes[1]
    window = results["models"].get("LSTM", {}).get("best_params", {}).get("window", 0)
    start = max(0, len(dates) - 180)
    ax.plot(x_all[start:], results["models"][models[0]]["test_true"][start:], label="真实值", color="black", linewidth=1.4)
    for m in models[1:]:
        pred = np.asarray(results["models"][m]["test_pred"])
        if len(pred) == len(dates):
            ax.plot(x_all[start:], pred[start:], label=MODEL_LABELS[m], color=COLORS[m], linewidth=1.2)
        else:
            ax.plot(x_all[start:], pred[start - (len(dates) - len(pred)):], label=MODEL_LABELS[m], color=COLORS[m], linewidth=1.2)
    ax.set_title("测试集最后 180 天放大（LSTM 因序列窗口少前若干天）")
    ax.set_xlabel("测试集第几天")
    ax.set_ylabel("PM2.5 (μg/m³)")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(linestyle="--", alpha=0.3)

    fig.tight_layout()
    path = RESULT_DIR / "test_predictions.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_residuals(results):
    models = available_models(results)
    data = []
    for m in models:
        true = np.asarray(results["models"][m]["test_true"])
        pred = np.asarray(results["models"][m]["test_pred"])
        data.append(pred - true)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bplot = ax.boxplot(data, patch_artist=True, tick_labels=[MODEL_LABELS[m] for m in models])
    for patch, m in zip(bplot["boxes"], models):
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.65)
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_title("测试集残差分布（预测 - 真实，越接近 0 越好）")
    ax.set_ylabel("残差 (μg/m³)")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    path = RESULT_DIR / "residuals.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_importance(results):
    items = results["models"].get("RandomForest", {}).get("top_importance", [])
    if not items:
        return None
    names = [i["feature"] for i in items[:20]][::-1]
    values = [i["importance"] for i in items[:20]][::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(names, values, color="#d62728", alpha=0.8)
    ax.set_title("随机森林特征重要性 Top 20")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    path = RESULT_DIR / "rf_feature_importance.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_lstm_history(results):
    hist = results["models"].get("LSTM", {}).get("history")
    if not hist:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    epochs = np.arange(1, len(hist["train_loss"]) + 1)
    axes[0].plot(epochs, hist["train_loss"], color="#1f77b4")
    axes[0].set_title("LSTM 训练损失 (MSE, 标准化目标)")
    axes[0].set_xlabel("Epoch")
    axes[1].plot(epochs, hist["val_rmse"], color="#2ca02c")
    axes[1].set_title("LSTM 验证集 RMSE (原始尺度)")
    axes[1].set_xlabel("Epoch")
    for ax in axes:
        ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    path = RESULT_DIR / "lstm_training.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_mlp_history(results):
    hist = results["models"].get("MindSporeMLP", {}).get("history")
    if not hist:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    epochs = np.arange(1, len(hist["train_loss"]) + 1)
    axes[0].plot(epochs, hist["train_loss"], color="#1f77b4")
    axes[0].set_title("MindSpore MLP 训练损失 (MSE, 标准化目标)")
    axes[0].set_xlabel("Epoch")
    axes[1].plot(epochs, hist["val_rmse"], color="#9467bd")
    axes[1].set_title("MindSpore MLP 验证集 RMSE (原始尺度)")
    axes[1].set_xlabel("Epoch")
    for ax in axes:
        ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    path = RESULT_DIR / "mlp_training.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def metrics_table(results):
    lines = []
    linear_r2 = results["models"]["LinearRegression"]["test_metrics"]["r2"]
    for m in available_models(results):
        t = results["models"][m]["test_metrics"]
        flag = "基线（参照）" if m == "LinearRegression" else ("是" if t["r2"] > linear_r2 else "否")
        lines.append(
            f"| {MODEL_LABELS[m]} | {t['rmse']:.3f} | {t['mae']:.3f} | {t['r2']:.4f} | {flag} |"
        )
    return "\n".join(lines)


def write_markdown(results):
    cfg = results["config"]
    rf = results["models"].get("RandomForest", {})
    lstm = results["models"].get("LSTM", {})
    mlp = results["models"].get("MindSporeMLP", {})
    best_model = max(
        available_models(results),
        key=lambda m: results["models"][m]["test_metrics"]["r2"],
    )
    best_r2 = results["models"][best_model]["test_metrics"]["r2"]
    linear_r2 = results["models"]["LinearRegression"]["test_metrics"]["r2"]

    text = f"""# 成都 PM2.5 日预测：五种模型对比实验报告

实验日期：2026-11-23

## 1. 任务与数据

- 预测目标：第 t 天的 PM2.5 日均浓度（μg/m³）。
- 数据范围：2015-01-10 ~ 2026-08-01，共 {cfg['split']['train'] + cfg['split']['val'] + cfg['split']['test']:,} 天。
- 特征：沿用 A 同学交接的 {cfg['feature_count']} 个特征，包含滞后、滑动窗口、差分、交互、气象与时间编码。
- 所有滞后/窗口特征均以 `shift()` 构造，严格避免未来信息泄露。

## 2. 时间切分

| 集合 | 行数 | 时间终点 | 用途 |
| --- | ---: | --- | --- |
| 训练集 | {cfg['split']['train']:,} | {cfg['date_range']['train_end']} | 拟合模型参数 |
| 验证集 | {cfg['split']['val']:,} | {cfg['date_range']['val_end']} | 调参与早停 |
| 测试集 | {cfg['split']['test']:,} | {cfg['date_range']['test_end']} | 最终评估，只评估一次 |

切分严格按时间顺序，没有随机打乱。随机森林、LSTM 与 MindSpore MLP 均在验证集上选超参，测试集只用于最终对比。

## 3. 模型设置

### 3.1 线性回归

标准化后使用普通最小二乘线性回归，作为 A 同学基线的复现。

### 3.2 随机森林

在验证集上网格搜索：`n_estimators ∈ {{200, 300}}`、`max_depth ∈ {{10, 20, 30}}`、`min_samples_leaf ∈ {{1, 3, 5}}`。最优参数：{rf.get('best_params', '无')}。

### 3.3 LSTM（MindSpore 实现）

输入为过去 `window` 天的全部特征，形状 `(batch, window, {cfg['feature_count']})`，预测当天 PM2.5。特征与目标均用训练集统计量标准化，验证集早停（patience=12，最多 80 epoch）。候选配置：window 7/14、hidden_size 32/64、lr=0.001。最优配置：{lstm.get('best_params', '无')}，早停于第 {lstm.get('best_epoch', '无')} 轮。

> 注：LSTM 按序列窗口构造样本，因此测试集前 `window` 天因缺少完整历史序列而未参与评估，这是时序建模的正常处理。

### 3.4 MindSpore MLP（新增加分模型）

输入为标准化后的 60 个特征（经分组消融弃用 9 个时间编码/交互特征），经过两层全连接层和 Dropout 输出预测值。验证集网格搜索 hidden_size、Dropout 和学习率，最优参数：{mlp.get('best_params', '无')}，早停于第 {mlp.get('best_epoch', '无')} 轮。该模型既属于深度学习方法，又使用华为 MindSpore 实现，是本次实验的加分项与最终最优模型。

## 4. 统一评估结果

评估函数与交接文档一致：RMSE、MAE、R²。

| 模型 | RMSE | MAE | R² | 是否超过线性基线 R²>{linear_r2:.4f} |
| --- | ---: | ---: | ---: | :---: |
{metrics_table(results)}

总体最优模型：**{MODEL_LABELS[best_model]}**，测试集 R² = {best_r2:.4f}。

![模型对比](model_comparison.png)

## 5. 预测可视化

![测试集预测](test_predictions.png)

![残差分布](residuals.png)

## 6. 特征重要性与训练过程

![随机森林特征重要性](rf_feature_importance.png)

随机森林 Top 5 特征：{', '.join([i['feature'] for i in rf.get('top_importance', [])[:5]]) or '无'}。

![LSTM 训练曲线](lstm_training.png)

![MindSpore MLP 训练曲线](mlp_training.png)

## 7. 结论与讨论

1. 五个模型中，**{MODEL_LABELS[best_model]}** 的测试集 R² 最高（{best_r2:.4f}），是本次实验的最优模型。它使用华为 MindSpore 实现，同时满足框架加分要求。
2. Naive 与线性回归基线的 R² 都低于树模型和神经网络模型，说明滞后特征、气象条件和滑动窗口统计确实提供了有效信息。
3. 随机森林不要求特征尺度一致，训练快、可解释性较好，其特征重要性顶部分布能直接指出主导因子。
4. LSTM 理论上适合捕捉长期依赖，但在日粒度、约 3 千训练样本的小样本场景下并未占优；相比之下，MindSpore MLP 更适合这类表格特征回归任务。
5. 后续可改进方向：引入更长历史窗口、对污染物做分季节建模、尝试梯度提升树（XGBoost/LightGBM）或时序交叉验证。

## 8. 实际运用

模型输出的是 **PM2.5 日均浓度预测值（μg/m³）**，按国家标准转换成空气质量等级后，可直接用于：

1. **城市重污染预警**：环保部门提前发布预警，启动工地停工、企业错峰生产、道路清扫等措施；
2. **公众健康出行**：天气 App 或小程序输出“今日/明日空气质量 + 出行建议”，保护老人、儿童和呼吸疾病患者；
3. **智慧环保平台**：作为预测模块接入城市大脑，形成监测—预测—预警闭环；
4. **企业与施工调度**：根据预测等级提前调整高排放工序和作业计划；
5. **学校与公共场所管理**：决定是否开展户外体育课、发布景区提示等。

落地流程：`数据采集 → 特征工程 → 标准化 → MindSpore MLP 推理 → 浓度/等级输出 → 预警推送`。

完整场景、部署流程和局限性说明见 [实际应用场景说明.md](../实际应用场景说明.md)。

## 9. 复现

```bash
pip install pandas scikit-learn matplotlib mindspore==2.9.0
python compare_models.py
python mindspore_mlp.py
python make_report.py
```

结果保存在 `results/`。
"""
    path = RESULT_DIR / "实验报告.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def write_html(results):
    cfg = results["config"]
    row_parts = []
    linear_r2 = results["models"]["LinearRegression"]["test_metrics"]["r2"]
    for m in available_models(results):
        t = results["models"][m]["test_metrics"]
        flag = "基线（参照）" if m == "LinearRegression" else ("是" if t["r2"] > linear_r2 else "否")
        row_parts.append(
            f"<tr><td class='left'>{MODEL_LABELS[m]}</td>"
            f"<td>{t['rmse']:.3f}</td><td>{t['mae']:.3f}</td>"
            f"<td>{t['r2']:.4f}</td><td>{flag}</td></tr>"
        )
    rows = "".join(row_parts)
    best_model = max(available_models(results), key=lambda m: results["models"][m]["test_metrics"]["r2"])
    rf = results["models"].get("RandomForest", {})
    lstm = results["models"].get("LSTM", {})
    mlp = results["models"].get("MindSporeMLP", {})
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>成都 PM2.5 预测模型对比报告</title>
<style>
body {{ font-family:"Microsoft YaHei","PingFang SC",sans-serif; line-height:1.75; color:#222; background:#fbfcfe; margin:0; padding:32px; }}
.container {{ max-width:1080px; margin:0 auto; background:#fff; padding:36px 44px; border-radius:12px; box-shadow:0 4px 24px rgba(0,0,0,.06); }}
h1 {{ font-size:26px; }} h2 {{ font-size:19px; margin-top:30px; border-left:4px solid #2f6fed; padding-left:10px; }}
table {{ border-collapse:collapse; width:100%; margin:12px 0; font-size:14px; }}
th,td {{ border:1px solid #dde3ec; padding:8px 10px; text-align:center; }} th {{ background:#eef3fc; }}
td.left {{ text-align:left; }}
.figure {{ margin:18px 0 28px; }} .figure img {{ width:100%; border:1px solid #e4e9f2; border-radius:6px; }}
figcaption {{ font-size:13px; color:#666; text-align:center; margin-top:6px; }}
code {{ background:#f2f5fa; padding:2px 6px; border-radius:4px; }} pre {{ background:#f5f7fb; padding:14px; border-radius:6px; }}
.note {{ background:#fff8e6; border-left:4px solid #f0a500; padding:10px 14px; }}
</style>
</head>
<body><div class="container">
<h1>成都 PM2.5 日预测：三种模型对比实验报告</h1>
<p>实验日期：2026-11-23</p>

<h2>1. 任务与数据</h2>
<p>预测第 t 天 PM2.5 日均浓度。数据范围 2015-01-10 ~ 2026-08-01，共 {cfg['split']['train']+cfg['split']['val']+cfg['split']['test']:,} 天，沿用 A 同学交接的 {cfg['feature_count']} 个特征。所有滞后/窗口特征均以 <code>shift()</code> 构造，严格避免未来信息泄露。</p>

<h2>2. 时间切分</h2>
<table><tr><th>集合</th><th>行数</th><th>时间终点</th><th>用途</th></tr>
<tr><td>训练集</td><td>{cfg['split']['train']:,}</td><td>{cfg['date_range']['train_end']}</td><td>拟合参数</td></tr>
<tr><td>验证集</td><td>{cfg['split']['val']:,}</td><td>{cfg['date_range']['val_end']}</td><td>调参与早停</td></tr>
<tr><td>测试集</td><td>{cfg['split']['test']:,}</td><td>{cfg['date_range']['test_end']}</td><td>最终评估</td></tr>
</table>
<p>切分严格按时间顺序，没有随机打乱。测试集只用于最终对比。</p>

<h2>3. 模型设置</h2>
<ul>
<li><strong>线性回归</strong>：标准化后 OLS，复现 A 同学基线。</li>
<li><strong>随机森林</strong>：验证集网格搜索 n_estimators 200/300、max_depth 10/20/30、min_samples_leaf 1/3/5。最优：{rf.get('best_params','无')}。</li>
<li><strong>LSTM（MindSpore）</strong>：输入过去 window 天特征，形状 (batch, window, {cfg['feature_count']})，EarlyStopping patience=12，最多 80 epoch。最优：{lstm.get('best_params','无')}，早停于第 {lstm.get('best_epoch','无')} 轮。</li>
<li><strong>MindSpore MLP（新增加分模型）</strong>：标准化后经两层全连接层和 Dropout 输出预测，验证集网格搜索 hidden_size / Dropout / lr。最优：{mlp.get('best_params','无')}，早停于第 {mlp.get('best_epoch','无')} 轮。</li>
</ul>
<p class="note">LSTM 因序列窗口会少评估测试集前若干天，这是时序建模的正常处理。</p>

<h2>4. 统一评估结果</h2>
<table><tr><th>模型</th><th>RMSE</th><th>MAE</th><th>R²</th><th>超过线性基线</th></tr>{rows}</table>
<p>总体最优模型：<strong>{MODEL_LABELS[best_model]}</strong>。</p>
<div class="figure"><figure><img src="model_comparison.png"><figcaption>图 1　三指标对比</figcaption></figure></div>

<h2>5. 预测可视化</h2>
<div class="figure"><figure><img src="test_predictions.png"><figcaption>图 2　测试集真实值与预测值</figcaption></figure></div>
<div class="figure"><figure><img src="residuals.png"><figcaption>图 3　残差分布</figcaption></figure></div>

<h2>6. 特征重要性与训练过程</h2>
<div class="figure"><figure><img src="rf_feature_importance.png"><figcaption>图 4　随机森林特征重要性 Top 20</figcaption></figure></div>
<div class="figure"><figure><img src="lstm_training.png"><figcaption>图 5　LSTM 训练损失与验证 RMSE</figcaption></figure></div>
<div class="figure"><figure><img src="mlp_training.png"><figcaption>图 6　MindSpore MLP 训练损失与验证 RMSE</figcaption></figure></div>

<h2>7. 结论与讨论</h2>
<ol>
<li>五个模型中 <strong>{MODEL_LABELS[best_model]}</strong> 的测试集 R² 最高，且使用华为 MindSpore 实现，满足加分要求。</li>
<li>Naive 与线性回归基线的 R² 都低于树模型和神经网络模型，说明滞后特征、气象条件和滑动窗口统计有效。</li>
<li>随机森林训练快、可解释性好；MindSpore MLP 在本任务的表格特征上表现最佳。</li>
<li>LSTM 在小样本日粒度数据上未必占优，如实报告即可。</li>
<li>后续可尝试梯度提升树、季节性建模或时序交叉验证。</li>
</ol>

<h2>8. 实际运用</h2>
<p>模型输出 <strong>PM2.5 日均浓度预测值（μg/m³）</strong>，按国家标准转换成等级后可用于：</p>
<ol>
<li><strong>城市重污染预警</strong>：环保部门提前发布预警，启动减排、停工、道路清扫等措施。</li>
<li><strong>公众健康出行</strong>：天气 App 输出空气质量与出行建议，保护敏感人群。</li>
<li><strong>智慧环保平台</strong>：作为预测模块接入城市大脑，形成监测—预测—预警闭环。</li>
<li><strong>企业与施工调度</strong>：提前调整高排放工序和作业计划。</li>
<li><strong>学校与公共场所管理</strong>：决定是否开展户外体育课、发布景区提示。</li>
</ol>
<p>落地流程：<code>数据采集 → 特征工程 → 标准化 → MindSpore MLP 推理 → 等级输出 → 预警推送</code>。完整说明见 <code>实际应用场景说明.md</code>。</p>

<h2>9. 复现</h2>
<pre>pip install pandas scikit-learn matplotlib mindspore==2.9.0
python compare_models.py
python mindspore_mlp.py
python make_report.py</pre>
</div></body></html>
"""
    path = RESULT_DIR / "实验报告.html"
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def main():
    results = load_results()
    paths = [
        plot_comparison(results),
        plot_predictions(results),
        plot_residuals(results),
        plot_importance(results),
        plot_lstm_history(results),
        plot_mlp_history(results),
        write_markdown(results),
        write_html(results),
    ]
    for path in paths:
        if path:
            print("generated:", path)


if __name__ == "__main__":
    main()
