"""多种子平均 + 特征分组消融实验

设计：
- 固定最优网络结构（256-128, dropout=0.1, lr=0.001），与 mindspore_mlp_results.json 一致；
- 3 个随机种子，对测试集预测取平均（集成）；
- 4 组特征做「留一消融」：full（全 69 维）+ 分别去掉其中一组；
- 沿用 config.json 的时序切分口径，保证与生产模型可比。

运行：
    python ablation_mlp.py

输出：
    results/ablation_mlp.json
"""

import json
import time
from pathlib import Path

import mindspore as ms
import mindspore.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from mindspore_mlp import MLPRegressor, evaluate, load_config, predict_batches

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "output"
RESULT_DIR = BASE_DIR / "results"
FEATURE_TABLE = DATA_DIR / "feature_table_chengdu.csv"
FEATURE_META = DATA_DIR / "feature_meta.json"

SEEDS = [42, 43, 44]
BEST_CFG = {"hidden1": 256, "hidden2": 128, "dropout": 0.1, "lr": 0.001}


def lags(pollutant, n=7):
    """生成某个污染物的滞后特征名，如 PM2.5_lag1..lag7。"""
    return [f"{pollutant}_lag{i}" for i in range(1, n + 1)]


# 4 组特征类
GROUPS = {
    "A_PM25_auto": (
        lags("PM2.5")
        + [f"PM2.5_rolling_{stat}_{w}" for w in (7, 14, 30) for stat in ("mean", "std", "min", "max")]
        + ["PM2.5_diff1", "PM2.5_diff2", "PM2.5_week_over_week"]
    ),
    "B_co_pollutants": (
        lags("PM10") + lags("NO2") + lags("O3_8h")
        + ["SO2_lag1", "CO_lag1"]
        + [f"PM10_rolling_{stat}_{w}" for w in (7, 14, 30) for stat in ("mean", "std")]
    ),
    "C_weather": [
        "temperature_2m", "relative_humidity_2m", "precipitation",
        "wind_speed_10m", "wind_direction_10m", "boundary_layer_height", "surface_pressure",
        "wind_speed_10m_rolling_mean_7", "boundary_layer_height_rolling_mean_7",
    ],
    "D_temporal_derived": [
        "month_sin", "month_cos", "doy_sin", "doy_cos", "is_weekend", "is_heating_season",
        "ventilation_proxy", "humidity_temp_interaction", "precip_wind_interaction",
    ],
}


def train_one(X_train, y_train, X_val, y_val, X_test, y_test, seed):
    """单个种子下训练一次，返回验证集 RMSE、最优轮数与测试集预测/指标。"""
    np.random.seed(seed)
    ms.set_seed(seed)

    x_scaler = StandardScaler()
    Xtr = x_scaler.fit_transform(X_train).astype(np.float32)
    Xva = x_scaler.transform(X_val).astype(np.float32)
    Xte = x_scaler.transform(X_test).astype(np.float32)

    y_scaler = StandardScaler()
    ytr = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel().astype(np.float32)
    yva = y_scaler.transform(y_val.reshape(-1, 1)).ravel().astype(np.float32)

    net = MLPRegressor(
        Xtr.shape[1],
        hidden1=BEST_CFG["hidden1"],
        hidden2=BEST_CFG["hidden2"],
        dropout=BEST_CFG["dropout"],
    )
    loss_fn = nn.HuberLoss(delta=1.0)
    optimizer = nn.Adam(net.trainable_params(), learning_rate=BEST_CFG["lr"], weight_decay=1e-5)
    train_cell = nn.TrainOneStepCell(nn.WithLossCell(net, loss_fn), optimizer)
    train_cell.set_train(True)

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = -1
    patience, max_epochs = 20, 120

    for epoch in range(1, max_epochs + 1):
        net.set_train(True)
        train_cell.set_train(True)
        perm = np.random.permutation(len(Xtr))
        epoch_loss = 0.0
        for idx in np.array_split(perm, max(1, int(np.ceil(len(perm) / 64)))):
            loss = train_cell(ms.Tensor(Xtr[idx]), ms.Tensor(ytr[idx].reshape(-1, 1)))
            epoch_loss += float(loss.asnumpy()) * len(idx)
        epoch_loss /= len(Xtr)

        net.set_train(False)
        pred_s = predict_batches(net, Xva).reshape(-1, 1)
        pred_orig = y_scaler.inverse_transform(pred_s).ravel()
        val_metrics = evaluate(y_val, pred_orig)

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_state = [p.asnumpy().copy() for p in net.trainable_params()]
            best_epoch = epoch

        if epoch - best_epoch >= patience:
            break

    # 恢复最优参数后评估测试集
    for param, values in zip(net.trainable_params(), best_state):
        param.set_data(ms.Tensor(values))

    pred_s = predict_batches(net, Xte).reshape(-1, 1)
    pred_test = y_scaler.inverse_transform(pred_s).ravel()

    return {
        "val_rmse": float(best_val_rmse),
        "best_epoch": best_epoch,
        "test_pred": pred_test,
        "test_metrics": evaluate(y_test, pred_test),
    }


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")

    with open(FEATURE_META, "r", encoding="utf-8") as f:
        meta = json.load(f)
    feature_cols = meta["feature_cols"]
    target = meta["target"]

    # 校验分组完整且无重复地覆盖全部特征
    grouped = [f for g in GROUPS.values() for f in g]
    assert sorted(grouped) == sorted(feature_cols), (
        f"分组与 feature_cols 不一致：分组 {len(grouped)} 个，元数据 {len(feature_cols)} 个"
    )
    print(f"分组校验通过：{len(feature_cols)} 个特征 -> "
          f"{ {k: len(v) for k, v in GROUPS.items()} }", flush=True)

    # 切分口径与生产模型一致（config.json）
    cfg = load_config()
    df = pd.read_csv(FEATURE_TABLE, parse_dates=["date_d"])
    n = len(df)
    train_end = cfg.get("train_end", int(n * 0.7))
    val_end = cfg.get("val_end", int(n * 0.85))
    test_end = cfg.get("test_end", n)
    train, val, test = df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:test_end]

    y_train = train[target].values
    y_val = val[target].values
    y_test = test[target].values
    print(f"数据：train={len(train)}, val={len(val)}, test={len(test)}", flush=True)

    # 消融配置：full + 去掉每一组
    configs = {"full": list(feature_cols)}
    for gname, gfeats in GROUPS.items():
        removed = set(gfeats)
        configs[f"drop_{gname}"] = [f for f in feature_cols if f not in removed]

    results = {}
    summary = []
    for cname, feats in configs.items():
        Xtr = train[feats].values
        Xva = val[feats].values
        Xte = test[feats].values

        seed_preds, seed_metrics = [], []
        print(f"\n=== {cname}（{len(feats)} 维） ===", flush=True)
        for seed in SEEDS:
            t0 = time.perf_counter()
            r = train_one(Xtr, y_train, Xva, y_val, Xte, y_test, seed)
            seed_preds.append(r["test_pred"])
            seed_metrics.append(r["test_metrics"])
            print(
                f"  seed={seed}  val_rmse={r['val_rmse']:.3f}  "
                f"test_rmse={r['test_metrics']['rmse']:.3f}  r2={r['test_metrics']['r2']:.4f}  "
                f"@ep{r['best_epoch']}  ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

        # 集成：3 个种子的预测取平均
        ens_pred = np.mean(seed_preds, axis=0)
        ens_metrics = evaluate(y_test, ens_pred)
        rmse_list = [m["rmse"] for m in seed_metrics]

        results[cname] = {
            "n_features": len(feats),
            "seeds": SEEDS,
            "per_seed_metrics": {str(s): m for s, m in zip(SEEDS, seed_metrics)},
            "ensemble_metrics": ens_metrics,
            "mean_rmse": float(np.mean(rmse_list)),
            "std_rmse": float(np.std(rmse_list)),
        }
        summary.append((
            cname, len(feats), ens_metrics["rmse"], ens_metrics["mae"],
            ens_metrics["r2"], float(np.mean(rmse_list)), float(np.std(rmse_list)),
        ))
        print(
            f"  -> 集成 rmse={ens_metrics['rmse']:.3f}  mae={ens_metrics['mae']:.3f}  "
            f"r2={ens_metrics['r2']:.4f}",
            flush=True,
        )

    # 汇总表
    print("\n===== 汇总（3 种子集成，测试集） =====", flush=True)
    print(f"{'config':22s} {'n':>3s} {'rmse':>8s} {'mae':>8s} {'r2':>8s} {'mean±std':>16s}", flush=True)
    for cname, nf, rmse, mae, r2, mean_r, std_r in summary:
        print(f"{cname:22s} {nf:3d} {rmse:8.3f} {mae:8.3f} {r2:8.4f} {mean_r:7.3f}±{std_r:.3f}", flush=True)

    out = {"best_cfg": BEST_CFG, "groups": GROUPS, "results": results}
    out_path = RESULT_DIR / "ablation_mlp.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存：{out_path}", flush=True)


if __name__ == "__main__":
    main()
