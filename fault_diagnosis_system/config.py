"""
故障诊断系统 - 全局配置文件
=============================
本项目基于 PyTorch 构建 PEM 电解水制氢设备的声学故障诊断系统。
采用波束成形增强后的声谱图作为输入，ConvLSTM（CNN+LSTM）作为核心模型。
"""

from pathlib import Path

# ======================== 项目路径 ========================
PROJECT_ROOT = Path(__file__).parent  # 项目根目录
DATASET_ROOT = PROJECT_ROOT.parent / "公开数据集以及公开的检测系统"
DATA_DIR = PROJECT_ROOT / "data"  # 原始音频数据存放目录
PROCESSED_DIR = PROJECT_ROOT / "processed"  # 预处理后的数据保存目录
MODEL_SAVE_DIR = PROJECT_ROOT / "checkpoints"  # 模型权重保存目录
LOG_DIR = PROJECT_ROOT / "logs"  # 训练日志保存目录
FIGURE_SAVE_DIR = PROJECT_ROOT / "figures"  # 图表输出目录
SPLIT_SAVE_DIR = PROJECT_ROOT / "splits"  # 数据集划分清单保存目录

# 自动创建所需目录
for d in [PROCESSED_DIR, MODEL_SAVE_DIR, LOG_DIR, FIGURE_SAVE_DIR, SPLIT_SAVE_DIR]:
    d.mkdir(exist_ok=True)

# ======================== 音频参数 ========================
SAMPLE_RATE = 44100  # 麦克风阵列采样率 (Hz)，覆盖制氢设备 20Hz-20kHz 范围
N_CHANNELS = 16  # 16 通道麦克风阵列
N_FFT = 1024  # STFT 的 FFT 点数
HOP_LENGTH = 512  # STFT 的帧移（50% 重叠）
N_MELS = 128  # Mel 频谱的频带数
DURATION = 2.0  # 每个样本的音频时长（秒）

# 计算每段音频对应的频谱图尺寸
# 时间帧数 ≈ sample_rate * duration / hop_length
N_FRAMES = int(SAMPLE_RATE * DURATION / HOP_LENGTH)  # ≈ 172 帧

# ======================== 故障类别定义 ========================
# PEM 电解水制氢设备 5 类故障 + 正常状态
LABEL_NAMES = [
    "正常",
    "电极故障（气泡异常）",
    "鼓风机故障",
    "水流管道故障",
    "氢气阀门故障",
    "氢气管道泄漏",
]
NUM_CLASSES = len(LABEL_NAMES)  # 6 分类（含正常）

# ======================== 模型超参数 ========================
# CNN 部分
CNN_CHANNELS = [16, 32, 64]  # 三层卷积的通道数
CNN_KERNEL_SIZES = [7, 5, 3]  # 每层卷积核大小
CNN_DROPOUT = 0.2  # CNN 中的 dropout

# LSTM 部分
LSTM_HIDDEN_SIZE = 64  # LSTM 隐状态维度
LSTM_NUM_LAYERS = 2  # LSTM 堆叠层数
LSTM_DROPOUT = 0.3  # LSTM 层间 dropout

# 分类器部分
FC_HIDDEN_SIZE = 128  # 全连接隐藏层维度
CLASSIFIER_DROPOUT = 0.3  # 分类器 dropout

# ======================== 训练超参数 ========================
BATCH_SIZE = 32  # 批大小
LEARNING_RATE = 1e-3  # 初始学习率
WEIGHT_DECAY = 1e-4  # L2 正则化系数
NUM_EPOCHS = 100  # 最大训练轮数
EARLY_STOPPING_PATIENCE = 15  # 早停容忍轮数
RANDOM_SEED = 42  # 随机种子

# 学习率调度
LR_SCHEDULER_FACTOR = 0.5  # 学习率衰减因子
LR_SCHEDULER_PATIENCE = 5  # 验证损失不改善的容忍轮数

# ======================== 数据集划分 ========================
TRAIN_RATIO = 0.7  # 训练集比例
VAL_RATIO = 0.15  # 验证集比例
TEST_RATIO = 0.15  # 测试集比例

# ======================== CWRU 轴承数据集配置 ========================
# CWRU Bearing Data Center 公开数据集路径
CWRU_DATA_DIR = Path(str(DATASET_ROOT / "轴承数据集"))
INDUSTRIAL_NOISE_DIR = Path(str(DATASET_ROOT / "工业噪音"))

# 轴承数据集参数（12kHz 驱动端 + 风扇端 + 48kHz 驱动端）
CWRU_SAMPLE_RATE = 12000  # 12kHz 采样率（48kHz 数据会下采样）
CWRU_DURATION = 1.0  # 每段窗口时长（秒）
CWRU_HOP_DURATION = 0.5  # 窗口步长（秒），50% 重叠

# CWRU 故障类别 → PEM 故障类别映射（6分类）
CWRU_CLASS_NAMES = [
    "Normal",           # → 正常
    "Ball",             # → 鼓风机故障（轴承滚珠 → 旋转鼓风机轴承）
    "Inner Race",       # → 水流管道故障（内圈 → 管道内部流道）
    "Outer Race 12",    # → 电极故障（12点钟方向 → 上部电极）
    "Outer Race 3",     # → 氢气阀门故障（3点钟方向 → 侧向阀门）
    "Outer Race 6",     # → 氢气管道泄漏（6点钟方向 → 底部管道）
]

# 噪声混合参数（模拟工厂环境）
NOISE_MIX_RATIO = 0.8  # 信号权重（1-ratio为噪声权重）
NOISE_TYPES = ["factory1", "factory2", "babble", "pink", "white"]  # 可用噪声类型

# ======================== AirCompressor 音频数据集配置 ========================
# 真实空压机故障音频数据集（与 PEM 制氢设备声学场景最接近）
AIRCOMPRESSOR_DATA_DIR = Path(
    str(DATASET_ROOT / "使用深度学习分类进行故障检测/faultDetection/AirCompressorDataset")
)
AIRCOMPRESSOR_SAMPLE_RATE = 16000  # 16kHz 音频
AIRCOMPRESSOR_DURATION = 1.0  # 每段窗口时长（秒）
AIRCOMPRESSOR_HOP_DURATION = 0.5  # 窗口步长（秒）
AIRCOMPRESSOR_N_FFT = 512  # STFT FFT 点数
AIRCOMPRESSOR_HOP_LENGTH = 256  # STFT 帧移
AIRCOMPRESSOR_N_MELS = 64  # Mel 频带数

# AirCompressor 8 类故障 → PEM 故障类别映射
# 空压机部件故障与 PEM 制氢设备旋转/往复机械部件高度对应
AIRCOMPRESSOR_CLASS_NAMES = [
    "Bearing",     # 轴承故障 → PEM 鼓风机/水泵轴承
    "Flywheel",    # 飞轮故障 → PEM 旋转部件动平衡
    "Healthy",     # 正常状态
    "LIV",         # 进气阀故障 → PEM 氢气阀门
    "LOV",         # 出气阀故障 → PEM 氧气阀门
    "NRV",         # 单向阀故障 → PEM 管道止回阀
    "Piston",      # 活塞故障 → PEM 压缩机/泵
    "Riderbelt",   # 传动带故障 → PEM 鼓风机皮带
]
AIRCOMPRESSOR_NUM_CLASSES = len(AIRCOMPRESSOR_CLASS_NAMES)  # 8 分类

# 噪声预过滤配置
# 消融实验结论（ablation_denoise.py → checkpoints/ablation/denoise_ablation_results.json）：
# 实验室数据集上维纳滤波把 macro F1 从 0.96 拉到 0.89，反而损害精度。
# 除非用真实嘈杂现场录音重新做消融，否则保持关闭。
DENOISE_METHOD = "wiener"  # 降噪方法: "wiener", "spectral_sub", None
DENOISE_ENABLED = False  # 是否启用降噪预过滤（当前应保持 False）

# ======================== MIMII DG 数据集配置 ========================
# DCASE 2022 Task 2 工业设备故障声学数据 (阀门/风扇/轴承/齿轮箱)
# 与 PEM 制氢设备的阀门、鼓风机、旋转机械部件高度对应
MIMII_DG_DATA_DIR = Path(
    str(DATASET_ROOT / "MIMII_DG")
)
MIMII_DG_SAMPLE_RATE = 16000
MIMII_DG_DURATION = 1.0
MIMII_DG_HOP_DURATION = 0.5
MIMII_DG_N_FFT = 512
MIMII_DG_HOP_LENGTH = 256
MIMII_DG_N_MELS = 64

# MIMII DG 5 分类 → PEM 故障类别映射
# valve=氢气阀门, fan=鼓风机, bearing=旋转轴承, gearbox=传动齿轮箱
MIMII_DG_CLASS_NAMES = [
    "Normal",          # 正常状态
    "Valve_Fault",     # 阀门故障 → PEM 氢气阀门故障
    "Fan_Fault",       # 风扇故障 → PEM 鼓风机故障
    "Bearing_Fault",   # 轴承故障 → PEM 旋转机械轴承故障
    "Gearbox_Fault",   # 齿轮箱故障 → PEM 传动系统故障
]
MIMII_DG_NUM_CLASSES = len(MIMII_DG_CLASS_NAMES)

# ======================== MIMII (2019 原版) 数据集配置 ========================
# Hitachi MIMII 2019：真实工业机器故障声学数据（阀门/风扇/水泵/滑轨）
# 16kHz、8 通道麦克风阵列、真实工厂背景噪声，与 PEM 制氢设备的
# 阀门、鼓风机、水泵部件高度对应。
# 目录结构 {machine}/id_XX/{normal,abnormal}/*.wav，10s/段。
MIMII_DATA_DIR = Path(
    str(DATASET_ROOT / "MIMII")
)
MIMII_SAMPLE_RATE = 16000
MIMII_DURATION = 1.0
MIMII_HOP_DURATION = 0.5
MIMII_N_FFT = 512
MIMII_HOP_LENGTH = 256
MIMII_N_MELS = 64

# MIMII 2019 机器类型 → PEM 故障类别映射（滑轨 slider 不映射 PEM 故障类）
# valve=氢气阀门, fan=鼓风机/风扇, pump=水泵/流体管道
MIMII_CLASS_NAMES = ["Valve_Fault", "Fan_Fault", "Pump_Fault"]
MIMII_NUM_CLASSES = len(MIMII_CLASS_NAMES)

# ======================== MAFAULDA 数据集配置 ========================
# SpectraQuest 旋转机械故障模拟台 (Machinery Fault Database)，含麦克风声道
# 6 类故障状态：正常 / 不平衡 / 水平不对中 / 垂直不对中 / 轴承内外圈故障
# 原始为 CSV（8 列，第 8 列 = 麦克风），50kHz → 下采样到 16kHz
MAFAULDA_DATA_DIR = Path(
    str(DATASET_ROOT / "MAFAULDA")
)
MAFAULDA_SAMPLE_RATE = 16000        # 目标采样率
MAFAULDA_ORIG_SAMPLE_RATE = 50000   # 麦克风原始采样率
MAFAULDA_DURATION = 1.0
MAFAULDA_HOP_DURATION = 0.5
MAFAULDA_N_FFT = 512
MAFAULDA_HOP_LENGTH = 256
MAFAULDA_N_MELS = 64

# MAFAULDA 5 故障类 → PEM 故障类别映射（Normal 作为全零负样本，不参与输出头）
MAFAULDA_CLASS_NAMES = [
    "Imbalance",                 # 不平衡 → PEM 旋转部件动平衡
    "Horizontal_Misalignment",   # 水平不对中 → PEM 轴系对中
    "Vertical_Misalignment",     # 垂直不对中 → PEM 轴系对中
    "Underhang_Bearing",         # 内圈轴承故障 → PEM 旋转机械轴承
    "Overhang_Bearing",          # 外圈轴承故障 → PEM 旋转机械轴承
]
MAFAULDA_NUM_CLASSES = len(MAFAULDA_CLASS_NAMES)

# ======================== GPLA-12 数据集配置 ========================
# 燃气管道泄漏声学数据 (12 类泄漏状态)
# 用于模拟 PEM 氢气管道泄漏检测场景
GPLA12_DATA_DIR = Path(
    str(DATASET_ROOT / "GPLA-12")
)
GPLA12_N_CLASSES = 12
GPLA12_N_MELS = 64
