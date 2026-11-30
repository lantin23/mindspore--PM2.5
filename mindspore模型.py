"""空气质量项目：加载训练好的 MindSpore MLP 并在测试集上评估。

1. 读 mindspore_mlp_results.json，拿到最优参数和 checkpoint 路径；
2. 按训练时的同样方式标准化测试集；
3. 加载 MindSpore checkpoint 到网络；
4. 输出 RMSE / MAE / R²，并生成预测图和说明文档。

运行：
    python mindspore模型.py

输出：
    results/model_results.json
    results/model_predictions.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mindspore as ms
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# 复用 MLP 脚本中定义好的网络、预测函数和统一配置
from mindspore_mlp import MLPRegressor, evaluate, load_config, predict_batches, select_features

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "output"
RESULT_DIR = BASE_DIR / "results"

FEATURE_TABLE = DATA_DIR / "feature_table_chengdu.csv"
FEATURE_META = DATA_DIR / "feature_meta.json"


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # 从模型的实验结果中读取最优配置和 checkpoint 路径
    with open(RESULT_DIR / "mindspore_mlp_results.json", "r", encoding="utf-8") as f:
        mlp_result = json.load(f)
    with open(FEATURE_META, "r", encoding="utf-8") as f:
        meta = json.load(f)

    feature_cols = select_features(meta["feature_cols"])  # 生产模型实际使用的 60 个特征
    target = meta["target"]                  # 预测目标：PM2.5
    cfg = mlp_result["best_params"]          # 网络搜索得到的最优参数
    ckpt_path = BASE_DIR / mlp_result["checkpoint"]     # 训练好的模型参数文件

    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    ms.set_seed(42)

    # 切分边界与训练脚本保持一致，避免数据更新后指标与 results JSON 不符。
    cfg_fixed = load_config()
    df = pd.read_csv(FEATURE_TABLE, parse_dates=["date_d"])
    n = len(df)

    # 按时序切分
    train_end = cfg_fixed.get("train_end", int(n * 0.7))
    val_end = cfg_fixed.get("val_end", int(n * 0.85))
    test_end = cfg_fixed.get("test_end", n)
    train, test = df.iloc[:train_end], df.iloc[val_end:test_end]

    # MLP 训练时做了标准化，推理时用训练集统计量进行 transform
    x_scaler = StandardScaler()
    x_scaler.fit(train[feature_cols].values)
    X_test = x_scaler.transform(test[feature_cols].values).astype(np.float32)
    y_test = test[target].values

    
    net = MLPRegressor(
        len(feature_cols),
        hidden1=cfg["hidden1"],
        hidden2=cfg["hidden2"],
        dropout=cfg["dropout"],
    )
    param_dict = ms.load_checkpoint(str(ckpt_path))
    ms.load_param_into_net(net, param_dict)

    net.set_train(False)
    pred_s = predict_batches(net, X_test).reshape(-1, 1)

    y_scaler = StandardScaler()
    y_scaler.fit(train[target].values.reshape(-1, 1))
    pred = y_scaler.inverse_transform(pred_s).ravel()
    metrics = evaluate(y_test, pred)

    result = {
        "model": "MindSporeMLP",
        "framework": "MindSpore " + ms.__version__,
        "checkpoint": mlp_result["checkpoint"],
        "best_params": cfg,
        "test_metrics": metrics,
    }
    with open(RESULT_DIR / "model_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    days = np.arange(len(y_test))
    plt.figure(figsize=(10, 4.2))
    plt.plot(days, y_test, label="真实值", color="black", linewidth=1.3)
    plt.plot(days, pred, label="MindSpore MLP 预测", color="#2ca02c", linewidth=1.1, alpha=0.85)
    plt.xlim(max(0, len(y_test) - 180), len(y_test))
    plt.title("MindSpore MLP 测试集最后 180 天预测效果")
    plt.xlabel("测试集第几天")
    plt.ylabel("PM2.5 (μg/m³)")
    plt.legend()
    plt.grid(linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "model_predictions.png", bbox_inches="tight")
    plt.close()

    print("模型：MindSpore MLP")
    print(f"测试集指标：RMSE={metrics['rmse']:.3f}, MAE={metrics['mae']:.3f}, R2={metrics['r2']:.4f}")
    print(f"结果已保存：{RESULT_DIR}")


if __name__ == "__main__":
    main()