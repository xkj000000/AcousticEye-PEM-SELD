# 故障诊断系统使用说明

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行演示（用模拟数据验证系统是否能跑通）
python main.py --mode demo

# 3. 用你的真实数据训练
python main.py --mode train --data_dir ./data

# 4. 对单个音频文件做故障诊断
python main.py --mode predict --model_path checkpoints/best_cnn_lstm_model.pth --audio_file test.wav
```

## 项目结构

```
fault_diagnosis_system/
├── config.py          # 全局配置（修改超参数来这里）
├── data_utils.py      # 数据加载、频谱图转换、数据集类
├── main.py            # 主入口（训练/评估/推理）
├── train.py           # 训练引擎
├── models/
│   └── cnn_lstm.py    # ConvLSTM / CNN / LSTM 模型定义
├── utils/
│   └── visualization.py  # 可视化工具
├── data/              # 放你的音频数据（按类别分子文件夹）
├── processed/         # 预处理后的数据缓存
├── checkpoints/       # 训练好的模型权重
└── logs/              # 训练日志
```

## 数据准备

把你的音频文件按类别放到 `data/` 下：

```
data/
├── 正常/
│   ├── normal_001.wav
│   └── normal_002.wav
├── 电极故障（气泡异常）/
│   ├── electrode_001.wav
│   └── ...
├── 鼓风机故障/
├── 水流管道故障/
├── 氢气阀门故障/
└── 氢气管道泄漏/
```

## 与其他模型对比

```bash
# 训练 CNN 模型
python main.py --mode train --model cnn

# 训练 LSTM 模型
python main.py --mode train --model lstm

# 训练 ConvLSTM（默认推荐）
python main.py --mode train --model cnn_lstm
```
