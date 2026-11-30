"""生成只聚焦 MindSpore MLP 模型的报告。

输入：results/mindspore_mlp_results.json
输出：results/实验报告.md、results/项目报告.html

把已经保存的指标和图表整理成报告。
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
MLP_RESULT = RESULT_DIR / "mindspore_mlp_results.json"


def load_result():
    with open(MLP_RESULT, "r", encoding="utf-8") as f:
        return json.load(f)


def write_markdown(data):
    metrics = data["test_metrics"]
    cfg = data["best_params"]
    text = f"""# 基于 MindSpore MLP 的成都 PM2.5 预测项目报告

## 1. 项目模型

使用华为 MindSpore 构建一个全连接神经网络（MLP），完成成都 PM2.5 日均浓度的回归预测

## 2. 数据与特征

- 数据范围：2015-01-10 至 2026-08-01，共 4,222 天。
- 特征数量：60 个，包含滞后特征、滑动窗口统计、差分特征、共污染物与气象要素（经分组消融弃用 9 个时间编码/交互特征）。
- 目标变量：PM2.5 日均浓度（μg/m³）。
- 严格按时间顺序划分：训练集 2,955 天、验证集 633 天、测试集 634 天。
- 所有滞后与滑动窗口特征都先 `shift()` 再计算，确保不使用未来信息。

## 3. 模型结构

本模型使用 MindSpore 2.9.0 实现，结构为：

`输入 60 维 → Dense({cfg['hidden1']}) → ReLU → Dropout({cfg['dropout']}) → Dense({cfg['hidden2']}) → ReLU → Dropout({cfg['dropout']}) → Dense(1)`

特点：

1. 全连接层学习特征之间的非线性组合；
2. ReLU 引入非线性表达能力；
3. Dropout 随机丢弃部分神经元，减轻过拟合；
4. 使用验证集早停，在第 {data['best_epoch']} 轮取得最佳效果。

## 4. 训练配置

| 配置项 | 取值 |
| --- | --- |
| 框架 | {data['framework']} |
| 设备 | CPU |
| 损失函数 | MSE（均方误差） |
| 优化器 | Adam |
| 学习率 | {cfg['lr']} |
| hidden1 | {cfg['hidden1']} |
| hidden2 | {cfg['hidden2']} |
| Dropout | {cfg['dropout']} |
| 最佳轮数 | {data['best_epoch']} |

## 5. 实验结果

| 指标 | 数值 |
| --- | ---: |
| 测试集 RMSE | **{metrics['rmse']:.3f}** |
| 测试集 MAE | **{metrics['mae']:.3f}** |
| 测试集 R² | **{metrics['r2']:.4f}** |

R² = {metrics['r2']:.4f} 表示模型能解释约 {metrics['r2'] * 100:.1f}% 的 PM2.5 日浓度波动；RMSE = {metrics['rmse']:.3f} μg/m³ 表示预测误差的量级。

![MLP 训练曲线](mlp_training.png)

![最优模型预测](best_model_predictions.png)

## 6. 机器学习运用

- **监督学习中的回归任务**：输出连续值 PM2.5 浓度；
- **特征工程**：使用滞后、滑动窗口、差分、交互项构造时间序列特征；
- **数据预处理**：特征与目标标准化，避免量纲差异影响训练；
- **过拟合控制**：Dropout 与验证集早停；
- **模型评估**：RMSE、MAE、R² 三个回归指标；
- **框架应用**：MindSpore 网络搭建、训练、保存 checkpoint 与推理。

## 7. 实际运用

模型输出 PM2.5 日均浓度预测值，可转换为空气质量等级，用于：

- 城市重污染预警；
- 天气 App 健康出行提醒；
- 智慧环保平台的预测模块；
- 企业与学校的排放/活动调度。

## 8. 复现步骤

```bash
pip install -r requirements.txt
python mindspore_mlp.py          # 重新训练模型（可选）
python mindspore模型.py          # 加载模型并评估
python demo_application.py       # 生成应用演示页面
python make_mlp_report.py        # 生成本报告
```

训练好的模型已放在 `model/`，因此不重新训练也能直接运行评估和演示。
"""
    path = RESULT_DIR / "项目报告.md"
    path.write_text(text, encoding="utf-8")
    return path


def write_html(data):
    metrics = data["test_metrics"]
    cfg = data["best_params"]
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>基于 MindSpore MLP 的 PM2.5 预测项目报告</title>
<style>
body {{ font-family:"Microsoft YaHei","PingFang SC",sans-serif; line-height:1.75; color:#222; background:#fbfcfe; margin:0; padding:32px; }}
.container {{ max-width:960px; margin:0 auto; background:#fff; padding:36px 44px; border-radius:12px; box-shadow:0 4px 24px rgba(0,0,0,.06); }}
h1 {{ font-size:25px; }} h2 {{ font-size:18px; margin-top:28px; border-left:4px solid #2f6fed; padding-left:10px; }}
table {{ border-collapse:collapse; width:100%; margin:12px 0; font-size:14px; }}
th,td {{ border:1px solid #dde3ec; padding:8px 10px; text-align:center; }} th {{ background:#eef3fc; }}
.figure {{ margin:18px 0 28px; }} .figure img {{ width:100%; border:1px solid #e4e9f2; border-radius:6px; }}
figcaption {{ font-size:13px; color:#666; text-align:center; margin-top:6px; }}
code {{ background:#f2f5fa; padding:2px 6px; border-radius:4px; }} pre {{ background:#f5f7fb; padding:14px; border-radius:6px; }}
.note {{ background:#f0f7ff; border-left:4px solid #2f6fed; padding:12px 16px; }}
</style>
</head>
<body><div class="container">
<h1>基于 MindSpore MLP 的成都 PM2.5 预测项目报告</h1>

<h2>1. 目标</h2>
<p>使用华为 MindSpore 构建全连接神经网络，完成 PM2.5 日均浓度回归预测。</p>

<h2>2. 数据与特征</h2>
<p>数据范围 2015-01-10 至 2026-08-01，共 4,222 天，60 个特征。严格按时间顺序划分：训练 2,955 天、验证 633 天、测试 634 天。所有滞后/窗口特征均使用 <code>shift()</code> 构造，避免未来信息泄露。</p>

<h2>3. 模型结构</h2>
<p><code>输入60维 → Dense({cfg['hidden1']}) → ReLU → Dropout({cfg['dropout']}) → Dense({cfg['hidden2']}) → ReLU → Dropout({cfg['dropout']}) → Dense(1)</code></p>
<p>使用 ReLU 引入非线性、Dropout 抑制过拟合，并通过验证集早停在第 {data['best_epoch']} 轮取得最佳参数。</p>

<h2>4. 训练配置</h2>
<table>
<tr><th>配置项</th><th>取值</th></tr>
<tr><td>框架</td><td>{data['framework']}</td></tr>
<tr><td>设备</td><td>CPU</td></tr>
<tr><td>损失函数</td><td>MSE</td></tr>
<tr><td>优化器</td><td>Adam</td></tr>
<tr><td>学习率</td><td>{cfg['lr']}</td></tr>
<tr><td>hidden1 / hidden2</td><td>{cfg['hidden1']} / {cfg['hidden2']}</td></tr>
<tr><td>Dropout</td><td>{cfg['dropout']}</td></tr>
</table>

<h2>5. 实验结果</h2>
<table>
<tr><th>指标</th><th>数值</th></tr>
<tr><td>RMSE</td><td><strong>{metrics['rmse']:.3f}</strong> μg/m³</td></tr>
<tr><td>MAE</td><td><strong>{metrics['mae']:.3f}</strong> μg/m³</td></tr>
<tr><td>R²</td><td><strong>{metrics['r2']:.4f}</strong></td></tr>
</table>
<div class="figure"><figure><img src="mlp_training.png"><figcaption>图 1　训练损失与验证 RMSE</figcaption></figure></div>
<div class="figure"><figure><img src="best_model_predictions.png"><figcaption>图 2　测试集最后 180 天预测效果</figcaption></figure></div>

<h2>6. 课程知识运用</h2>
<p>本项目覆盖监督学习回归、特征工程、标准化、Dropout/早停正则化、RMSE/MAE/R² 评估，以及 MindSpore 框架下的模型构建与推理。</p>

<h2>7. MindSpore 模型说明</h2>
<p class="note">网络搭建、训练、checkpoint 保存与推理均使用华为 MindSpore 2.9.0 完成</p>

<h2>8. 实际运用</h2>
<p>模型输出 PM2.5 浓度并可转换为空气质量等级，用于城市预警、健康出行建议、智慧环保平台和企业/学校调度。演示页面：<code>results/demo_应用演示.html</code>。</p>

<h2>9. 复现</h2>
<pre>pip install -r requirements.txt
python mindspore_mlp.py
python mindspore模型.py
python demo_application.py
python make_mlp_report.py</pre>
</div></body></html>
"""
    path = RESULT_DIR / "项目报告.html"
    path.write_text(html, encoding="utf-8")
    return path


def main():
    data = load_result()
    for path in [write_markdown(data), write_html(data)]:
        print("generated:", path)


if __name__ == "__main__":
    main()
