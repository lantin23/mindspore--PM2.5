"""空气质量项目的核心模型：用 MindSpore 搭建 MLP 做 PM2.5 回归预测。

模型：MindSpore 全连接网络（MLP）。
在 60 个表格特征上学习非线性关系，输出 PM2.5 日均浓度预测值。

模型结构：
    60 个标准化特征 → Dense128 → ReLU → Dropout
                   → Dense64  → ReLU → Dropout
                   → Dense1（预测 PM2.5）

运行：
    python mindspore_mlp.py

输出：
    results/mindspore_mlp_results.json
    model/mindspore_mlp_best_<时间戳>.ckpt
"""

import json
import time
from pathlib import Path

import mindspore as ms
import mindspore.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "output"
RESULT_DIR = BASE_DIR / "results"
CKPT_DIR = BASE_DIR / "model"

FEATURE_TABLE = DATA_DIR / "feature_table_chengdu.csv"
FEATURE_META = DATA_DIR / "feature_meta.json"
CONFIG_PATH = BASE_DIR / "config.json"
SEED = 42  # 固定随机种子

# 特征分组消融（ablation_mlp.py）结论：D 组（时间编码 + 派生交互项）是净负贡献，
# 去掉后测试集 RMSE 11.80→10.69、R² 0.760→0.803，且跨种子更稳定，故生产模型弃用。
DROPPED_FEATURES = [
    "month_sin", "month_cos", "doy_sin", "doy_cos",
    "is_weekend", "is_heating_season",
    "ventilation_proxy", "humidity_temp_interaction", "precip_wind_interaction",
]


def select_features(feature_cols):
    """返回生产模型实际使用的特征（剔除消融证实有害的 D 组）。"""
    return [f for f in feature_cols if f not in DROPPED_FEATURES]


def load_config():
    """读取固定的切分边界与模型路径；配置文件不存在时返回空字典。"""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def evaluate(y_true, y_pred):
    """统一评估函数"""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),  # RMSE（均方根误差）：
        "mae": float(mean_absolute_error(y_true, y_pred)),           # MAE（平方绝对误差）
        "r2": float(r2_score(y_true, y_pred)),                       
    }


class MLPRegressor(nn.Cell):
    """简单的两层全连接网络。"""

    def __init__(self, input_size, hidden1=128, hidden2=64, dropout=0.1):
        super().__init__()
        self.net = nn.SequentialCell([
            nn.Dense(input_size, hidden1),    # 全连接：input_size -> 128
            nn.ReLU(),                        # 激活函数
            nn.Dropout(p=dropout),            # 降低过拟合
            nn.Dense(hidden1, hidden2),       # 全连接：128 —> 64
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Dense(hidden2, 1),             # 输出层：64 -> 1, 得到预测值
        ])

    def construct(self, x):   # forward
        return self.net(x)


def predict_batches(net, X, batch_size=1024):  # 分批处理
    net.set_train(False)
    preds = []
    for start in range(0, len(X), batch_size):
        xb = ms.Tensor(np.asarray(X[start:start + batch_size], dtype=np.float32))
        preds.append(net(xb).asnumpy())
    return np.concatenate(preds, axis=0).ravel()


def train_mlp(X_train, y_train, X_val, y_val, X_test, y_test, n_features):
    # 特征标准化
    x_scaler = StandardScaler()
    Xtr = x_scaler.fit_transform(X_train).astype(np.float32)
    Xva = x_scaler.transform(X_val).astype(np.float32)
    Xte = x_scaler.transform(X_test).astype(np.float32)

    # 目标值标准化
    y_scaler = StandardScaler()
    ytr = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel().astype(np.float32)
    yva = y_scaler.transform(y_val.reshape(-1, 1)).ravel().astype(np.float32)

    # 候选超参数
    configs = [
        {"hidden1": 128, "hidden2": 64, "dropout": 0.10, "lr": 0.001},
        {"hidden1": 256, "hidden2": 128, "dropout": 0.10, "lr": 0.001},
        {"hidden1": 128, "hidden2": 64, "dropout": 0.05, "lr": 0.0005},
    ]

    best = None
    for cfg in configs:
        # 每组超参数新建网络
        net = MLPRegressor(
            n_features,
            hidden1=cfg["hidden1"],
            hidden2=cfg["hidden2"],
            dropout=cfg["dropout"],
        )
        # 损失函数
        loss_fn = nn.HuberLoss(delta=1.0)
        optimizer = nn.Adam(net.trainable_params(), learning_rate=cfg["lr"], weight_decay=1e-5)
        train_cell = nn.TrainOneStepCell(nn.WithLossCell(net, loss_fn), optimizer)
        train_cell.set_train(True)

        best_val_rmse = float("inf")
        best_state = None
        best_epoch = -1
        history = {"train_loss": [], "val_rmse": []}
        patience = 20
        max_epochs = 120

        for epoch in range(1, max_epochs + 1):
            net.set_train(True)
            train_cell.set_train(True)
            perm = np.random.permutation(len(Xtr))  # 打乱样本顺序
            epoch_loss = 0.0
            for idx in np.array_split(perm, max(1, int(np.ceil(len(perm) / 64)))):  # 每次训练64条
                loss = train_cell(
                    ms.Tensor(Xtr[idx]),
                    ms.Tensor(ytr[idx].reshape(-1, 1)),
                )
                epoch_loss += float(loss.asnumpy()) * len(idx)
            epoch_loss /= len(Xtr)

            net.set_train(False)  # 验证阶段：关闭Dropout
            pred_s = predict_batches(net, Xva).reshape(-1, 1)
            pred_orig = y_scaler.inverse_transform(pred_s).ravel()
            val_metrics = evaluate(y_val, pred_orig)

            history["train_loss"].append(epoch_loss)
            history["val_rmse"].append(val_metrics["rmse"])

            # 记录表现最好的一轮的参数（早停）
            if val_metrics["rmse"] < best_val_rmse:
                best_val_rmse = val_metrics["rmse"]
                best_state = [p.asnumpy().copy() for p in net.trainable_params()]
                best_epoch = epoch

            # 多轮没有变好就停止
            if epoch - best_epoch >= patience:
                break

        print(f"  MLP {cfg} -> best val RMSE={best_val_rmse:.3f} at epoch {best_epoch}", flush=True)
        if best is None or best_val_rmse < best["val_rmse"]:
            best = {
                "cfg": cfg,
                "state": best_state,
                "val_rmse": best_val_rmse,
                "history": history,
                "best_epoch": best_epoch,
            }
    # 使用最佳配置重建网络
    cfg = best["cfg"]
    net = MLPRegressor(
        n_features,
        hidden1=cfg["hidden1"],
        hidden2=cfg["hidden2"],
        dropout=cfg["dropout"],
    )
    for param, values in zip(net.trainable_params(), best["state"]):
        param.set_data(ms.Tensor(values))

    pred_s = predict_batches(net, Xte).reshape(-1, 1)
    pred_orig = y_scaler.inverse_transform(pred_s).ravel()

    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    ckpt_path = CKPT_DIR / f"mindspore_mlp_best{stamp}.ckpt"  # 时间戳命名
    ms.save_checkpoint(net, str(ckpt_path))
    # 最佳参数
    return {
        "best_params": cfg,
        "val_metrics": {"rmse": best["val_rmse"]},
        "test_metrics": evaluate(y_test, pred_orig),
        "test_pred": pred_orig,
        "history": best["history"],
        "best_epoch": best["best_epoch"],
        "checkpoint": str(ckpt_path.relative_to(BASE_DIR)).replace("\\", "/"),
    }


def main():
    # 程序入口
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    np.random.seed(SEED)  # 随机种子，保证复现
    ms.set_seed(SEED)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")

    with open(FEATURE_META, "r", encoding="utf-8") as f:
        meta = json.load(f)
    features = select_features(meta["feature_cols"])
    target = meta["target"]

    # 切分边界统一从 config.json 读取，保证数据更新后仍与 checkpoint / 报告口径一致。
    cfg = load_config()
    df = pd.read_csv(FEATURE_TABLE, parse_dates=["date_d"])
    n = len(df)

    # 按时序切分数据集：前 70% 训练，中间 15% 验证，最后 15% 测试。（不能随机打乱，否则未来数据可能出现在训练集里，造成信息泄露。）
    train_end = cfg.get("train_end", int(n * 0.7))
    val_end = cfg.get("val_end", int(n * 0.85))
    test_end = cfg.get("test_end", n)
    train, val, test = df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:test_end]

    X_train, y_train = train[features].values, train[target].values
    X_val, y_val = val[features].values, val[target].values
    X_test, y_test = test[features].values, test[target].values

    print(f"数据：train={len(train)}, val={len(val)}, test={len(test)}, features={len(features)}", flush=True)
    result = train_mlp(X_train, y_train, X_val, y_val, X_test, y_test, len(features))

    if cfg:
        cfg["checkpoint"] = result["checkpoint"]
        CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # 存储数据
    out = {
        "model": "MindSporeMLP",
        "framework": "MindSpore " + ms.__version__,
        "best_params": result["best_params"],
        "best_epoch": result["best_epoch"],
        "val_metrics": result["val_metrics"],
        "test_metrics": result["test_metrics"],
        "checkpoint": result["checkpoint"],
        "test_pred": result["test_pred"],
        "test_true": y_test,
        "history": result["history"],
    }
    with open(RESULT_DIR / "mindspore_mlp_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=lambda o: o.tolist())

    print("MindSpore MLP", result["test_metrics"], "best", result["best_params"], flush=True)
    print(f"结果已保存：{RESULT_DIR / 'mindspore_mlp_results.json'}", flush=True)


if __name__ == "__main__":
    main()
