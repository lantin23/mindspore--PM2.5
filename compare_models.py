"""成都 PM2.5 日预测：Naive / 线性回归 / 随机森林 / LSTM 统一对比实验。

【新手阅读提示】
1. 本文件只做一件事：用同一份数据、同一种切分方式、同一套评价指标，比较四个模型。
2. 四个模型分别是：
   - Naive：拿“昨天的 PM2.5”当成今天的预测，是最简单的参照物。
   - 线性回归：学习特征的线性加权和，是最经典的回归模型。
   - 随机森林：很多棵决策树投票/取平均，擅长处理非线性关系。
   - LSTM：一种循环神经网络，适合处理“有先后顺序”的序列数据。
3. 阅读顺序建议：先看 main()，再依次看 train_linear / train_random_forest / train_lstm。

沿用 A 同学交接的 69 个特征、时间顺序切分和统一评估函数。
LSTM 使用 MindSpore 实现，避免额外安装 PyTorch。
"""

import json          # 保存和读取 json 格式的实验配置、结果
import random        # 固定 Python 随机种子，保证结果可复现
import time          # 统计实验耗时
from pathlib import Path  # 用面向对象的方式处理文件路径

import mindspore as ms          # 华为深度学习框架，用来搭建和训练 LSTM
import mindspore.nn as nn       # MindSpore 的神经网络层：LSTM、Dense、MSELoss 等
import numpy as np              # 数值计算库，主要处理数组/矩阵
import pandas as pd             # 表格数据处理库，用来读取 CSV

# sklearn 是常用机器学习库
from sklearn.ensemble import RandomForestRegressor  # 随机森林回归模型
from sklearn.linear_model import LinearRegression   # 线性回归模型
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # 评价指标
from sklearn.preprocessing import StandardScaler    # 特征标准化工具

# 复用生产模型的 config.json 读取，保证切分口径与 MLP 一致（见 mindspore_mlp.py）
from mindspore_mlp import load_config

# -----------------------------------------------------------------------------
# 路径配置
# -----------------------------------------------------------------------------
# __file__ 是当前脚本的路径；resolve() 得到绝对路径；parent 是它的上一级目录
BASE_DIR = Path(__file__).resolve().parent
# 数据来自 A 同学的项目包，位于当前工作区上一级目录
DATA_DIR = BASE_DIR / "data" / "output"
OUT_DIR = BASE_DIR / "results"
FEATURE_TABLE = DATA_DIR / "feature_table_chengdu.csv"
FEATURE_META = DATA_DIR / "feature_meta.json"

# 随机种子：把随机过程“固定住”，别人重跑代码时能得到几乎一样的结果
SEED = 42


def set_seed(seed=SEED):
    """同时固定多个库的随机种子。

    为什么需要：
    - 随机森林会随机抽样特征；
    - LSTM 会随机初始化权重、随机打乱 batch；
    不固定种子的话，每次运行结果都会略有不同，不方便对比。
    """
    random.seed(seed)
    np.random.seed(seed)
    ms.set_seed(seed)


def evaluate(y_true, y_pred):
    """A 同学交接文档中指定的统一评估函数。

    三个指标的含义（回归任务常用）：
    - RMSE：均方根误差。对大误差更敏感，值越小越好。
    - MAE：平均绝对误差。直观表示“平均差了多少 μg/m³”，越小越好。
    - R²：决定系数。可以理解为模型解释了多少数据波动，越接近 1 越好。
      0 表示和“用平均值预测”差不多；负数表示比平均值还差。
    """
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def to_builtin(obj):
    """把 numpy 数组/标量递归转成 Python 原生类型，方便写入 JSON。

    为什么需要：
    json.dump() 认识 Python 的 int/float/list/dict，但不认识 numpy.ndarray。
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    return obj


# -----------------------------------------------------------------------------
# LSTM 模型定义
# -----------------------------------------------------------------------------
class LSTMRegressor(nn.Cell):
    """用 MindSpore 定义的一个简单 LSTM 回归网络。

    网络结构：
    输入 (batch, window, 特征数)
        → LSTM 层（记住过去若干天的模式）
        → 取最后一个时间步的隐藏状态 h_n
        → 全连接层 Dense 输出 1 个数（当天 PM2.5 预测值）

    nn.Cell 是 MindSpore 中所有网络模块的基类，类似 PyTorch 的 nn.Module。
    """

    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super().__init__()
        # input_size: 每个时间步输入多少个特征（本项目是 69）
        # hidden_size: LSTM 内部记忆单元大小，越大表达能力越强，也越容易过拟合
        # batch_first=True: 输入形状写成 (batch_size, seq_len, features)，更好理解
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        # 全连接层：把 LSTM 输出的 hidden_size 维向量压缩成 1 个预测值
        self.fc = nn.Dense(hidden_size, 1)

    def construct(self, x):
        """前向传播：输入数据，返回预测值。

        MindSpore 把前向传播函数叫 construct，PyTorch 里通常叫 forward。
        """
        # LSTM 返回 (所有时间步输出, (最后隐藏状态 h_n, 最后细胞状态 c_n))
        # 我们只取 h_n 的最后一层的输出 h_n[-1]，它总结了整段历史
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])


def make_sequences(X, y, window):
    """把普通表格数据改造成 LSTM 需要的“序列样本”。

    这是时序建模最关键的一步：
    - 普通模型：第 i 行用第 i 行的特征预测第 i 行的 y。
    - LSTM：用第 i-window ~ i-1 行共 window 天的特征，预测第 i 天的 y。

    举例 window=7：
        X 的第 0~6 行 → 预测 y[7]
        X 的第 1~7 行 → 预测 y[8]
        ...
    这样模型看到的是“过去一周的变化过程”，而不是孤立的一天。
    """
    xs, ys = [], []
    for i in range(window, len(X)):
        xs.append(X[i - window:i])   # 注意切片不包含右端点 i，所以不会偷看当天
        ys.append(y[i])              # 标签是第 i 天的真实 PM2.5
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def predict_batches(net, X, batch_size=1024):
    """分批预测，避免一次性把所有数据塞进内存。

    net.set_train(False) 很重要：切换到“推理模式”。
    LSTM 训练时如果用了 Dropout，推理时必须关闭，否则每次预测结果都不同。
    """
    net.set_train(False)
    preds = []
    for start in range(0, len(X), batch_size):
        batch = ms.Tensor(np.asarray(X[start:start + batch_size], dtype=np.float32))
        preds.append(net(batch).asnumpy())
    return np.concatenate(preds, axis=0).ravel()


# -----------------------------------------------------------------------------
# 模型一：线性回归
# -----------------------------------------------------------------------------
def train_linear(X_train, y_train, X_val, y_val, X_test, y_test, feature_cols):
    """训练线性回归，并 return 验证集/测试集指标。

    为什么要标准化：
    线性回归本身不强制要求标准化，但不同特征量纲差异很大
    （例如 PM2.5 是几十，风速是几），标准化后系数更可读，也便于和其他模型统一处理。

    fit_transform vs transform：
    - fit_transform：只在训练集上用，学习均值和标准差并转换；
    - transform：在验证/测试集上用，复用训练集学到的均值和标准差。
      绝对不能对验证/测试集再 fit，否则会造成信息泄露。
    """
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_s, y_train)   # 拟合：求解最合适的权重 w 和偏置 b

    pred_val = model.predict(X_val_s)
    pred_test = model.predict(X_test_s)

    # 系数绝对值越大，说明该特征对预测影响越大（在线性模型中）
    coef = pd.Series(model.coef_, index=feature_cols).sort_values(key=abs, ascending=False)

    return {
        "val_metrics": evaluate(y_val, pred_val),
        "test_metrics": evaluate(y_test, pred_test),
        "test_pred": pred_test,
        "top_coefficients": [
            {"feature": k, "coef": float(v)} for k, v in coef.head(20).items()
        ],
    }


# -----------------------------------------------------------------------------
# 模型二：随机森林
# -----------------------------------------------------------------------------
def train_random_forest(X_train, y_train, X_val, y_val, X_test, y_test, feature_cols):
    """网格搜索随机森林超参数，并在测试集上评估最优模型。

    超参数（hyperparameter）是训练前人为设定的参数，例如树的棵数、树的最大深度。
    网格搜索（grid search）就是把候选组合都试一遍，挑验证集 RMSE 最小的那组。

    三个超参数的含义：
    - n_estimators：树的数量。太少不稳，太多收益递减且变慢。
    - max_depth：树的最大深度。太深容易过拟合（死记训练数据）。
    - min_samples_leaf：叶子节点最少样本数。越大越保守，抗过拟合。
    """
    candidates = [
        {"n_estimators": n, "max_depth": d, "min_samples_leaf": m}
        for n in (200, 300)
        for d in (10, 20, 30)
        for m in (1, 3, 5)
    ]

    best = None
    for params in candidates:
        # n_jobs=-1 表示用所有 CPU 核心并行训练，加快速度
        model = RandomForestRegressor(**params, n_jobs=-1, random_state=SEED)
        model.fit(X_train, y_train)
        pred_val = model.predict(X_val)
        metrics = evaluate(y_val, pred_val)

        # 用验证集（不是测试集）挑模型，避免把测试集“调到过拟合”
        if best is None or metrics["rmse"] < best["val_metrics"]["rmse"]:
            best = {"params": params, "model": model, "val_metrics": metrics}
        print(f"  RF {params} -> val RMSE={metrics['rmse']:.3f}, R2={metrics['r2']:.4f}", flush=True)

    model = best["model"]
    pred_test = model.predict(X_test)

    # 随机森林能给出特征重要性：某个特征在树中被用来分裂时带来多少收益
    importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)

    return {
        "best_params": best["params"],
        "val_metrics": best["val_metrics"],
        "test_metrics": evaluate(y_test, pred_test),
        "test_pred": pred_test,
        "top_importance": [
            {"feature": k, "importance": float(v)} for k, v in importance.head(25).items()
        ],
    }


# -----------------------------------------------------------------------------
# 模型三：LSTM
# -----------------------------------------------------------------------------
def train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, n_features):
    """训练 LSTM，并通过早停（early stopping）选择最佳轮数。

    LSTM 对特征尺度敏感，所以 X 和 y 都要标准化。
    注意：y 标准化后训练，预测时要 inverse_transform 还原回 μg/m³ 单位，
    否则 RMSE/MAE 的数根本没有物理意义。
    """
    x_scaler = StandardScaler()
    X_train_s = x_scaler.fit_transform(X_train).astype(np.float32)
    X_val_s = x_scaler.transform(X_val).astype(np.float32)
    X_test_s = x_scaler.transform(X_test).astype(np.float32)

    y_scaler = StandardScaler()
    y_train_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel().astype(np.float32)
    y_val_s = y_scaler.transform(y_val.reshape(-1, 1)).ravel().astype(np.float32)

    # 三组候选配置：只做小范围搜索，避免训练时间过长
    # window: 用过去多少天预测今天
    # hidden_size: LSTM 记忆单元个数
    # lr: 学习率，控制每次参数更新的步长
    configs = [
        {"window": 7, "hidden_size": 32, "num_layers": 1, "lr": 0.001},
        {"window": 7, "hidden_size": 64, "num_layers": 1, "lr": 0.001},
        {"window": 14, "hidden_size": 64, "num_layers": 1, "lr": 0.001},
    ]

    best = None
    for cfg in configs:
        window = cfg["window"]
        # 分别对训练/验证集构造序列，不跨越切分边界，避免泄露
        Xtr_seq, ytr_seq = make_sequences(X_train_s, y_train_s, window)
        Xva_seq, yva_seq = make_sequences(X_val_s, y_val_s, window)
        # y_val 也要跳过前 window 天，才能和序列一一对应
        y_val_orig = y_val[window:]

        net = LSTMRegressor(
            input_size=n_features,
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
        )
        # MSE（均方误差）是回归任务最常用的损失函数
        loss_fn = nn.MSELoss()
        # Adam 是一种自适应学习率优化器，比普通 SGD 更容易调
        optimizer = nn.Adam(net.trainable_params(), learning_rate=cfg["lr"])
        # TrainOneStepCell = 网络 + 损失 + 优化器，调用一次就完成“前向→算损失→反向→更新”
        train_cell = nn.TrainOneStepCell(nn.WithLossCell(net, loss_fn), optimizer)
        train_cell.set_train(True)

        best_val_rmse = float("inf")
        best_state = None
        best_epoch = -1
        history = {"train_loss": [], "val_rmse": []}
        patience = 12   # 连续 12 轮验证集没变好就停止，防止过拟合和浪费时间
        max_epochs = 80 # epoch：把全部训练数据过一遍算一个 epoch

        for epoch in range(1, max_epochs + 1):
            # ---- 训练阶段 ----
            net.set_train(True)
            train_cell.set_train(True)
            perm = np.random.permutation(len(Xtr_seq))  # 每轮打乱样本顺序
            epoch_loss = 0.0

            # mini-batch：一次只喂 64 条序列，兼顾速度和梯度稳定性
            for idx in np.array_split(perm, max(1, int(np.ceil(len(perm) / 64)))):
                xb = ms.Tensor(Xtr_seq[idx])
                yb = ms.Tensor(ytr_seq[idx].reshape(-1, 1))
                loss = train_cell(xb, yb)
                epoch_loss += float(loss.asnumpy()) * len(idx)
            epoch_loss /= len(Xtr_seq)

            # ---- 验证阶段 ----
            net.set_train(False)
            pred_s = predict_batches(net, Xva_seq).reshape(-1, 1)
            # 把标准化后的预测值还原成 μg/m³，才能和真实值比较
            pred_orig = y_scaler.inverse_transform(pred_s).ravel()
            val_metrics = evaluate(y_val_orig, pred_orig)

            history["train_loss"].append(epoch_loss)
            history["val_rmse"].append(val_metrics["rmse"])

            # 记录验证集表现最好的那组参数（这就是早停的核心）
            if val_metrics["rmse"] < best_val_rmse:
                best_val_rmse = val_metrics["rmse"]
                best_state = [p.asnumpy().copy() for p in net.trainable_params()]
                best_epoch = epoch

            if epoch - best_epoch >= patience:
                break

        print(
            f"  LSTM {cfg} -> best val RMSE={best_val_rmse:.3f} at epoch {best_epoch}",
            flush=True,
        )
        # 在所有配置里挑验证集 RMSE 最小的
        if best is None or best_val_rmse < best["val_rmse"]:
            best = {
                "config": cfg,
                "state": best_state,
                "val_rmse": best_val_rmse,
                "history": history,
                "best_epoch": best_epoch,
            }

    # ---- 用最优配置在测试集上做最终评估（只看这一次） ----
    cfg = best["config"]
    window = cfg["window"]
    Xte_seq, _ = make_sequences(X_test_s, y_test.astype(np.float32), window)
    # 测试集前 window 天没有完整历史，无法构造序列，因此不参与评估
    y_test_seq = y_test[window:]

    net = LSTMRegressor(
        input_size=n_features,
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
    )
    # 把之前保存的最佳参数加载回网络
    for param, values in zip(net.trainable_params(), best["state"]):
        param.set_data(ms.Tensor(values))

    pred_s = predict_batches(net, Xte_seq).reshape(-1, 1)
    pred_orig = y_scaler.inverse_transform(pred_s).ravel()

    return {
        "best_params": cfg,
        "val_metrics": {"rmse": best["val_rmse"]},
        "test_metrics": evaluate(y_test_seq, pred_orig),
        "test_pred": pred_orig,
        "test_true": y_test_seq,
        "history": best["history"],
        "best_epoch": best["best_epoch"],
    }


# -----------------------------------------------------------------------------
# 主流程
# -----------------------------------------------------------------------------
def main():
    """整个实验的入口函数。

    按顺序做：
    1. 读数据和特征名单
    2. 按时间顺序切分 train/val/test
    3. 跑四个模型
    4. 汇总指标并保存 results.json
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed()
    # PYNATIVE_MODE：边执行边解释，容易调试；CPU：用中央处理器训练
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")

    # 读取特征元数据：里面告诉我们目标列叫什么、哪些列是特征
    with open(FEATURE_META, "r", encoding="utf-8") as f:
        meta = json.load(f)
    feature_cols = meta["feature_cols"]  # 69 个特征名
    target = meta["target"]              # 'PM2.5'

    # 读取特征表；parse_dates 把日期字符串转成真正的日期类型
    df = pd.read_csv(FEATURE_TABLE, parse_dates=["date_d"])
    n = len(df)

    # 时间序列切分：训练/验证/测试按时间顺序（前 70% / 中 15% / 后 15%）。
    # 【重点】绝对不能随机打乱！否则 2024 年数据可能出现在训练集，2023 年在测试集，
    # 模型等于“看过未来”，指标会虚高。
    # 切分边界统一从 config.json 读取，与 MLP 落在同一测试段上，指标才可直接对比。
    cfg_fixed = load_config()
    train_end = cfg_fixed.get("train_end", int(n * 0.7))
    val_end = cfg_fixed.get("val_end", int(n * 0.85))
    test_end = cfg_fixed.get("test_end", n)
    train, val, test = df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:test_end]

    # X = 特征矩阵（模型输入），y = 目标向量（模型要预测的值）
    X_train = train[feature_cols].values
    y_train = train[target].values
    X_val = val[feature_cols].values
    y_val = val[target].values
    X_test = test[feature_cols].values
    y_test = test[target].values

    print(f"数据行数={n}, 特征数={len(feature_cols)}", flush=True)
    print(f"train={len(train)}, val={len(val)}, test={len(test)}", flush=True)

    # results 用来收集所有模型的指标，最后统一写入 JSON
    results = {
        "config": {
            "seed": SEED,
            "framework": "MindSpore " + ms.__version__,
            "device": "CPU",
            "split": {"train": len(train), "val": len(val), "test": len(test)},
            "feature_count": len(feature_cols),
            "target": target,
            "date_range": {
                "train_end": str(train["date_d"].iloc[-1].date()),
                "val_end": str(val["date_d"].iloc[-1].date()),
                "test_end": str(test["date_d"].iloc[-1].date()),
            },
        },
        "models": {},
    }

    started = time.perf_counter()

    # 模型 0：Naive 基线。PM2.5_lag1 就是“昨天的 PM2.5”
    naive_pred = test["PM2.5_lag1"].values
    results["models"]["Naive"] = {
        "test_metrics": evaluate(y_test, naive_pred),
        "test_pred": naive_pred,
        "test_true": y_test,
    }
    print("Naive", results["models"]["Naive"]["test_metrics"], flush=True)

    # 模型 1：线性回归
    print("\n训练线性回归...", flush=True)
    lr = train_linear(X_train, y_train, X_val, y_val, X_test, y_test, feature_cols)
    results["models"]["LinearRegression"] = {
        "test_metrics": lr["test_metrics"],
        "val_metrics": lr["val_metrics"],
        "test_pred": lr["test_pred"],
        "test_true": y_test,
        "top_coefficients": lr["top_coefficients"],
    }
    print("LinearRegression", lr["test_metrics"], flush=True)

    # 模型 2：随机森林
    print("\n训练随机森林（网格搜索）...", flush=True)
    rf = train_random_forest(X_train, y_train, X_val, y_val, X_test, y_test, feature_cols)
    results["models"]["RandomForest"] = {
        "test_metrics": rf["test_metrics"],
        "val_metrics": rf["val_metrics"],
        "best_params": rf["best_params"],
        "test_pred": rf["test_pred"],
        "test_true": y_test,
        "top_importance": rf["top_importance"],
    }
    print("RandomForest", rf["test_metrics"], "best", rf["best_params"], flush=True)

    # 模型 3：LSTM
    print("\n训练 LSTM（MindSpore，小网格 + 早停）...", flush=True)
    lstm = train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, len(feature_cols))
    results["models"]["LSTM"] = {
        "test_metrics": lstm["test_metrics"],
        "val_metrics": lstm["val_metrics"],
        "best_params": lstm["best_params"],
        "test_pred": lstm["test_pred"],
        "test_true": lstm["test_true"],
        "history": lstm["history"],
        "best_epoch": lstm["best_epoch"],
    }
    print("LSTM", lstm["test_metrics"], "best", lstm["best_params"], flush=True)

    results["config"]["total_seconds"] = time.perf_counter() - started
    results["test_dates"] = [d.strftime("%Y-%m-%d") for d in test["date_d"]]

    out_path = OUT_DIR / "results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        # 用 ensure_ascii=False 保留中文，indent=2 让文件缩进美观
        json.dump(to_builtin(results), f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存：{out_path}", flush=True)


if __name__ == "__main__":
    # Python 约定：只有直接运行本文件时才执行 main()；
    # 被别的脚本 import 时不会自动执行，方便复用函数。
    main()
