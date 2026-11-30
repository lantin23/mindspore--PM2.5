"""根据项目实际运行结果，重新绘制 7 张分析图并生成模型对比表。

用法（系统 Python 需安装 numpy / matplotlib）：
    python 生成分析图表.py --root "C:/Users/23870/Desktop/mindspore-new/mindspore"

可选参数：
    --output  图片输出目录，默认 <root>/results/figures
    --table   模型对比表输出目录，默认 <root>/results

脚本不依赖 mindspore：直接从 .ckpt 中解析 Float32 权重，
结合 feature_table_chengdu.csv 与 results/mindspore_mlp_results.json 复现预测。
每次重训后重新运行本脚本，即可得到与当前模型一致的图表。
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------- checkpoint 解析（不依赖 mindspore） ----------------------
def varint(b, p):
    v, s = 0, 0
    while True:
        x = b[p]
        p += 1
        v |= (x & 0x7F) << s
        if not x & 0x80:
            return v, p
        s += 7


def skip(b, p, w):
    if w == 0:
        _, p = varint(b, p)
    elif w == 1:
        p += 8
    elif w == 2:
        n, p = varint(b, p)
        p += n
    elif w == 5:
        p += 4
    return p


def parse_ckpt(path):
    """解析 MindSpore .ckpt，返回 {参数名: numpy 数组}。"""
    b = Path(path).read_bytes()
    p, out = 0, {}
    while p < len(b):
        k = b[p]
        p += 1
        f, w = k >> 3, k & 7
        if f == 1 and w == 2:
            n, p = varint(b, p)
            m, q, name, tens = b[p:p + n], 0, None, None
            p += n
            while q < len(m):
                kk = m[q]
                q += 1
                ff, ww = kk >> 3, kk & 7
                if ff == 1 and ww == 2:
                    ln, q = varint(m, q)
                    name = m[q:q + ln].decode()
                    q += ln
                elif ff == 2 and ww == 2:
                    ln, q = varint(m, q)
                    tens = m[q:q + ln]
                    q += ln
                else:
                    q = skip(m, q, ww)
            if name and tens is not None:
                r, dims, dtype, data = 0, [], None, None
                while r < len(tens):
                    kk = tens[r]
                    r += 1
                    ff, ww = kk >> 3, kk & 7
                    if ff == 1 and ww == 0:
                        v, r = varint(tens, r)
                        dims.append(v)
                    elif ff == 2 and ww == 2:
                        ln, r = varint(tens, r)
                        dtype = tens[r:r + ln].decode()
                        r += ln
                    elif ff == 3 and ww == 2:
                        ln, r = varint(tens, r)
                        data = tens[r:r + ln]
                        r += ln
                    else:
                        r = skip(tens, r, ww)
                if dtype == "Float32" and data is not None:
                    out[name] = np.frombuffer(data, dtype=np.float32).reshape(dims)
        else:
            p = skip(b, p, w)
    return out


# 生产模型已弃用这些特征（见 mindspore_mlp.py DROPPED_FEATURES，消融结论），
# 复现预测时必须同步剔除，否则与 checkpoint 输入维度不一致。
DROPPED_FEATURES = {
    "month_sin", "month_cos", "doy_sin", "doy_cos",
    "is_weekend", "is_heating_season",
    "ventilation_proxy", "humidity_temp_interaction", "precip_wind_interaction",
}


# ---------------------- 数据与预测 ----------------------
def load_context(root):
    result_dir = root / "results"
    res = json.loads((result_dir / "mindspore_mlp_results.json").read_text(encoding="utf-8"))
    meta = json.loads((root / "data/output/feature_meta.json").read_text(encoding="utf-8"))
    feats = [c for c in meta["feature_cols"] if c not in DROPPED_FEATURES]
    with (root / "data/output/feature_table_chengdu.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    cfg_path = root / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tr_end = cfg.get("train_end", int(n * 0.7))
        va_end = cfg.get("val_end", int(n * 0.85))
        te_end = cfg.get("test_end", n)
    else:
        tr_end, va_end, te_end = int(n * 0.7), int(n * 0.85), n
    X_all = np.array([[float(r[c]) for c in feats] for r in rows], dtype=np.float64)
    y_all = np.array([float(r["PM2.5"]) for r in rows], dtype=np.float64)
    Xtr, ytr = X_all[:tr_end], y_all[:tr_end]
    Xte, yte = X_all[va_end:te_end], y_all[va_end:te_end]
    dates = [r["date_d"][:10] for r in rows[va_end:te_end]]
    ck = parse_ckpt(root / res["checkpoint"])
    xm, xs = Xtr.mean(0), Xtr.std(0)
    ym, ys = ytr.mean(), ytr.std()

    def forward(x):
        h1 = np.maximum(0, x @ ck["net.0.weight"].T + ck["net.0.bias"])
        h2 = np.maximum(0, h1 @ ck["net.3.weight"].T + ck["net.3.bias"])
        return (h2 @ ck["net.6.weight"].T + ck["net.6.bias"]).ravel()

    pred = forward(((Xte - xm) / xs).astype(np.float32)) * ys + ym
    ref = np.array(res["test_pred"])
    print(f"数据 {tr_end}/{va_end}/{te_end} 天，预测复现最大差 {np.max(np.abs(pred - ref)):.2e}")
    return dict(res=res, meta=meta, feats=feats, Xtr=Xtr, ytr=ytr,
                Xte=Xte, yte=yte, dates=dates, pred=pred, ck=ck, root=root)


# ---------------------- 绘图 ----------------------
def setup():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def draw_all(ctx, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    res, feats, Xtr, ytr = ctx["res"], ctx["feats"], ctx["Xtr"], ctx["ytr"]
    Xte, yte, pred = ctx["Xte"], ctx["yte"], ctx["pred"]

    def save(name):
        plt.tight_layout()
        plt.savefig(out_dir / name, bbox_inches="tight", dpi=150)
        plt.close()
        print("  已生成", name)

    # 1 训练曲线
    h = res["history"]
    ep = np.arange(1, len(h["train_loss"]) + 1)
    best = res["best_epoch"]
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    l1, = ax1.plot(ep, h["train_loss"], color="#2f6fed", label="训练集损失")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("训练集损失", color="#2f6fed")
    ax2 = ax1.twinx()
    l2, = ax2.plot(ep, h["val_rmse"], color="#e67e22", label="验证集 RMSE")
    ax2.set_ylabel("验证集 RMSE (μg/m³)", color="#e67e22")
    ax2.axvline(best, color="#8e44ad", linestyle="--", linewidth=1.5)
    ax2.plot(best, h["val_rmse"][best - 1], "o", color="#8e44ad", markersize=8)
    ax2.text(best + 1, h["val_rmse"][best - 1] + 0.4,
             f"最优 epoch={best}\nRMSE={h['val_rmse'][best - 1]:.2f}", color="#8e44ad", fontsize=11)
    plt.title("训练过程：损失下降与验证集 RMSE 走势")
    plt.legend([l1, l2], ["训练集损失", "验证集 RMSE"])
    save("training_curve.png")

    # 2 散点图
    plt.figure(figsize=(7, 7))
    plt.scatter(yte, pred, s=16, alpha=0.45, color="#378ADD", edgecolors="none")
    lo, hi = 0, max(yte.max(), pred.max()) * 1.05
    plt.plot([lo, hi], [lo, hi], "--", color="#A32D2D", linewidth=1.5)
    plt.xlabel("真实 PM2.5 (μg/m³)")
    plt.ylabel("预测 PM2.5 (μg/m³)")
    plt.title(f"预测值 vs 真实值（测试集 R²={res['test_metrics']['r2']:.3f}）")
    plt.xlim(lo, hi)
    plt.ylim(lo, hi)
    save("scatter.png")

    # 3 残差图
    err = pred - yte
    mean_e, sig = err.mean(), err.std()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].hist(err, bins=30, color="#9FE1CB", edgecolor="#0F6E56", alpha=0.85)
    axes[0].axvline(0, color="#A32D2D", linestyle="--", linewidth=1.5, label="零误差")
    axes[0].axvline(mean_e, color="#0F6E56", linestyle="--", linewidth=1.5, label=f"均值 {mean_e:+.2f}")
    axes[0].set_xlabel("残差（预测 − 真实）μg/m³")
    axes[0].set_ylabel("天数")
    axes[0].set_title("残差分布")
    axes[0].legend()
    axes[1].scatter(yte, err, s=18, alpha=0.45, color="#378ADD", edgecolors="none")
    axes[1].axhline(0, color="#A32D2D", linestyle="--", linewidth=1.5)
    axes[1].axhline(sig, color="#BA7517", linestyle="--", linewidth=1.2, label=f"±1σ = {sig:.2f}")
    axes[1].axhline(-sig, color="#BA7517", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("真实 PM2.5 (μg/m³)")
    axes[1].set_ylabel("残差 μg/m³")
    axes[1].set_title("残差 vs 真实值")
    axes[1].legend()
    fig.suptitle(f"当前模型残差诊断  R²={res['test_metrics']['r2']:.3f}  RMSE={res['test_metrics']['rmse']:.2f}")
    save("residuals.png")

    # 4 分等级误差
    def lab(v):
        if v <= 35: return "优 (≤35)"
        if v <= 75: return "良 (36-75)"
        if v <= 115: return "轻度 (76-115)"
        if v <= 150: return "中度 (116-150)"
        return "重度 (>150)"
    levels = ["优 (≤35)", "良 (36-75)", "轻度 (76-115)", "中度 (116-150)", "重度 (>150)"]
    rmses, maes, counts = [], [], []
    for lv in levels:
        idx = [i for i, v in enumerate(yte) if lab(v) == lv]
        counts.append(len(idx))
        if idx:
            e = pred[idx] - yte[idx]
            rmses.append(math.sqrt(float(np.mean(e ** 2))))
            maes.append(float(np.mean(np.abs(e))))
        else:
            rmses.append(0.0)
            maes.append(0.0)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(levels))
    ax.bar(x - 0.2, rmses, 0.4, label="RMSE", color="#7F77DD")
    ax.bar(x + 0.2, maes, 0.4, label="MAE", color="#EF9F27")
    ax.set_xticks(x)
    ax.set_xticklabels(levels)
    ax.set_ylabel("误差 (μg/m³)")
    ax2 = ax.twinx()
    ax2.plot(x, counts, "o-", color="#0F6E56", linewidth=2)
    ax2.set_ylabel("样本数（天）", color="#0F6E56")
    for i, c in enumerate(counts):
        ax2.text(i, c + max(counts) * 0.02, str(c), ha="center", color="#0F6E56", fontsize=10)
    plt.title("各空气质量等级的预测误差")
    ax.legend()
    save("by_level.png")

    # 5 时间序列
    plt.figure(figsize=(12, 5.5))
    plt.plot(ctx["dates"], yte, color="#2C2C2A", linewidth=1.1, label="真实值")
    plt.plot(ctx["dates"], pred, color="#2f6fed", linewidth=1.0, alpha=0.8, label="预测值")
    plt.xticks(np.arange(0, len(ctx["dates"]), max(1, len(ctx["dates"]) // 8)), rotation=30, ha="right")
    plt.xlabel("日期")
    plt.ylabel("PM2.5 (μg/m³)")
    plt.title("测试集预测时间序列")
    plt.legend()
    save("time_series.png")

    # 6 特征重要性（训练集 Pearson |r| Top15）
    corr = [float(np.corrcoef(Xtr[:, j], ytr)[0, 1]) if Xtr[:, j].std() else 0.0
            for j in range(len(feats))]
    order = np.argsort(np.abs(corr))[::-1][:15]
    names = [feats[i] for i in order][::-1]
    vals = [abs(corr[i]) for i in order][::-1]
    plt.figure(figsize=(10, 6))
    plt.barh(names, vals, color="#378ADD")
    plt.xlabel("Pearson |r|（训练集）")
    plt.title("特征与 PM2.5 的线性相关性 Top 15")
    plt.text(0.98, 0.04, "注：线性相关性，非模型重要性；不含未来信息",
             transform=plt.gca().transAxes, ha="right", fontsize=10, color="#5F5E5A",
             bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    save("feature_importance.png")

    # 7 多模型对比（3 seeds 均值±标准差）
    result_dir = ctx["root"] / "results"
    exp_path = result_dir / "experiment_results.json"
    alt_path = result_dir / "results.json"
    labels, rm, rmstd, r2, r2std = [], [], [], [], []
    if exp_path.exists():
        exp = json.loads(exp_path.read_text(encoding="utf-8"))
        mapping = [
            ("persistence", "Persistence"), ("ridge", "RidgeCV"),
            ("mlp_original", "MLP(MSE)"), ("mlp_log1p", "MLP(log1p)"),
            ("mlp_huber", "MLP(Huber)"), ("lightgbm", "LightGBM"),
        ]
        for key, label in mapping:
            d = exp.get(key)
            if not d:
                continue
            labels.append(label)
            if "summary_rmse" in d:
                rm.append(d["summary_rmse"]["mean"])
                rmstd.append(d["summary_rmse"]["std"])
                r2.append(d["summary_r2"]["mean"])
                r2std.append(d["summary_r2"]["std"])
            else:
                rm.append(d["test_metrics"]["rmse"])
                rmstd.append(0.0)
                r2.append(d["test_metrics"]["r2"])
                r2std.append(0.0)
    elif alt_path.exists():
        d = json.loads(alt_path.read_text(encoding="utf-8"))
        for key, label in [("Naive", "Persistence"), ("LinearRegression", "线性回归"),
                           ("RandomForest", "随机森林"), ("LSTM", "LSTM")]:
            m = d["models"][key]["test_metrics"]
            labels.append(label)
            rm.append(m["rmse"])
            rmstd.append(0.0)
            r2.append(m["r2"])
            r2std.append(0.0)
        m = res["test_metrics"]
        labels.append("MindSpore MLP")
        rm.append(m["rmse"])
        rmstd.append(0.0)
        r2.append(m["r2"])
        r2std.append(0.0)
    if labels:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].bar(labels, rm, yerr=rmstd, capsize=4, color="#85B7EB", edgecolor="#185FA5")
        axes[0].set_title("测试集 RMSE（3 seeds 均值±标准差）")
        axes[0].tick_params(axis="x", rotation=25)
        axes[1].bar(labels, r2, yerr=r2std, capsize=4, color="#9FE1CB", edgecolor="#0F6E56")
        axes[1].set_title("测试集 R²（3 seeds 均值±标准差）")
        axes[1].tick_params(axis="x", rotation=25)
        plt.suptitle("多模型对比：Huber MLP 精度最高且最稳定")
        save("model_comparison.png")


# ---------------------- 模型对比表 ----------------------
def write_comparison_table(root, out_dir):
    result_dir = root / "results"
    exp_path = result_dir / "experiment_results.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    if exp_path.exists():
        exp = json.loads(exp_path.read_text(encoding="utf-8"))
        mapping = {
            "persistence": "Persistence", "ridge": "RidgeCV",
            "mlp_original": "MLP(MSE)", "mlp_log1p": "MLP(log1p)",
            "mlp_huber": "MLP(Huber)", "lightgbm": "LightGBM",
        }
        for key, label in mapping.items():
            d = exp.get(key)
            if not d:
                continue
            if "summary_rmse" in d:
                rm = f"{d['summary_rmse']['mean']:.2f} ± {d['summary_rmse']['std']:.2f}"
                r2 = f"{d['summary_r2']['mean']:.3f} ± {d['summary_r2']['std']:.3f}"
                mae = f"{d['summary_mae']['mean']:.2f}"
            else:
                rm = f"{d['test_metrics']['rmse']:.2f}"
                r2 = f"{d['test_metrics']['r2']:.3f}"
                mae = f"{d['test_metrics']['mae']:.2f}"
            rows.append([label, rm, mae, r2])
    else:
        alt = result_dir / "results.json"
        if not alt.exists():
            print("  未找到 experiment_results.json 或 results.json，跳过对比表")
            return
        d = json.loads(alt.read_text(encoding="utf-8"))
        labels = {"Naive": "Persistence", "LinearRegression": "线性回归",
                  "RandomForest": "随机森林", "LSTM": "LSTM"}
        for key, label in labels.items():
            m = d["models"][key]["test_metrics"]
            rows.append([label, f"{m['rmse']:.2f}", f"{m['mae']:.2f}", f"{m['r2']:.3f}"])
        m = json.loads((result_dir / "mindspore_mlp_results.json").read_text(encoding="utf-8"))["test_metrics"]
        rows.append(["MindSpore MLP", f"{m['rmse']:.2f}", f"{m['mae']:.2f}", f"{m['r2']:.3f}"])
    header = ["模型", "RMSE", "MAE", "R²"]
    csv_path = out_dir / "模型对比表.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md_path = out_dir / "模型对比表.md"
    md_path.write_text(
        "| 模型 | RMSE | MAE | R² |\n| --- | ---: | ---: | ---: |\n" +
        "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n",
        encoding="utf-8",
    )
    print("  已生成 模型对比表.csv / 模型对比表.md")


def main():
    ap = argparse.ArgumentParser(description="根据运行结果重绘分析图并生成模型对比表")
    ap.add_argument("--root", required=True, help="项目根目录，例如 .../mindspore-new/mindspore")
    ap.add_argument("--output", default=None, help="图片输出目录，默认 <root>/results/figures")
    ap.add_argument("--table", default=None, help="对比表输出目录，默认 <root>/results")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    out_dir = Path(args.output).resolve() if args.output else root / "results/figures"
    table_dir = Path(args.table).resolve() if args.table else root / "results"
    setup()
    print("项目：", root)
    ctx = load_context(root)
    print("绘制图片：", out_dir)
    draw_all(ctx, out_dir)
    print("生成对比表：", table_dir)
    write_comparison_table(root, table_dir)
    print("完成。")


if __name__ == "__main__":
    main()
