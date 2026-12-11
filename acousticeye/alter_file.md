## 20261129 监测页面与响应速度

- 新版实时监测/录音回看，默认0.5秒检查、自动跟随新BOOT场次；明确显示采集、学习进度、输出、积压与可信方向。原始/两路增强分别绘图，停止与过期不显示为新声音。
- 预览改0.5秒独立发布、无变化不重写WAV；分析缓存有界，图表与试听共用不可变快照，检查WAV/状态代次避免时间错配。向量化包络和声谱聚合、查色表、跳过未变化绘图并取消旧请求。
- 原HTTP重算中位60.4ms，缓存请求约15.3ms；冷计算含试听准备约54–87ms，不保证所有请求更快。首次分离仍此前约50秒，算法/学习长度未改。
- 152项回归137通过15跳过，分离环境引擎5项、预览/分析12项通过；实际浏览器检查历史音频与隔离状态夹具。报告/截图在recordings/review/20261129_monitor_v2，文档同步。仅重启声谱服务，未连接硬件或操作用户录音器。

## 20261129 启动入口清理

- 按用户要求删除8个重复/旧版录音启动脚本，将中间逻辑合入唯一 `start_wifi_recording.cmd`。根目录仅保留录音、Wi-Fi配置、声谱查看3个CMD；默认算法与BOOT行为沿用，试验通过参数选择。
- 构建/离线处理工具移入 `tools/maintenance/`并修正相对路径，ODAS错误提示同步。VS Code删除旧USB任务，改为当前Wi-Fi录音及声谱任务。
- 新增`使用说明.txt`，整理README与相关操作文档，原始录音、算法代码/配置和依赖保留。未启动接收器或操作硬件。

## 20261129 方向约束进入实际音频滤波

- 新增 `srp_guided_filter.py`，提供受保护LCMV与方向相位频率归属校正。LearnedEngine先学习基础F，再用近期可信SRP证据调整实际推理F；保持未约束学习状态，支持只定位一路时抑制其对另一输出的串音，方向/数值不可靠时回退。
- 增加独立试验入口/配置，默认仍用已认可的WPE+ILRMA。基础最新F单独保存，模型更新/逐帧/事件/模型请求记录实际方法和生效比例，原存储清理规则沿用。
- 完整C回放两路51.968秒无丢样/削波，7代；完整与实时速度回放各100模型窗口无丢弃。首次输出47.128秒，真实外部模型/新Wi-Fi/快速移动未验证。147项回归132通过15跳过，分离环境引擎5项通过。
- 完整音频与报告存 `recordings/review/20261129_srp_guided_lcmv/` 和 `20261129_srp_guided_alignment/`，详细说明 `docs/direction_guided_separation.md`。已知控制未显示C稳定提升，试听尚未确认，不将模型零陷下降冒充真实串音改善；此次未操作用户硬件或接收器。

## 20261129 SRP-PHAT主方向与六对GCC-PHAT诊断

- 沿用ODAS原生SRP-PHAT-HSDA/Kalman，新增按采集时刻关联分量的有界轨迹历史；无法匹配/过期/缺帧明确标未确认，短时预测保留预测标记。LED新鲜度同时校验墙钟和采样时钟。
- 新增`.localization/`日志：约5Hz轨迹、1Hz六对GCC时差候选/物理边界/SRP预测对照；由存储管理轮转，manifest列路径。事件JSON每段方向有效比例、模型请求方法/原生ID一并补齐。详见docs/localization_srp_gcc.md。
- 两路完整回放与已认可WPE输出逐字节一致；原始素材未改、未连接硬件。报告recordings/review/20261129_localization；弱源仍有未确认方向，不以旧方向补成全通过。142项回归127通过15可选跳过，缓冲引擎5项在可选环境通过。

## 20261129 残余串音：NARA-WPE + ILRMA

- 用户试听匹配音量的6–18秒候选后确认“串音更轻，目标保留”；默认缓冲引擎加入发布版NARA-WPE0.0.11。三次初始/一次热更新，保存初始与最新预测器，并保留额外上下文与过渡区。Wi-Fi、BOOT、事件/模型接口沿用；未占用硬件。
- 实际比较下载的FastMNMF2、WPE、Norbert与t/GGD-ILRMA，保留测量和许可证；未将无明确改善或计算过慢的方法冒充实时。完整改进回放、报告、A/B与声谱对照在recordings/review/20261129_wpe_buffered；说明docs/residual_improvement_20261129.md。
- 可回退start_ilrma_without_wpe.cmd。普通环境132项回归118通过14跳过；可选环境WPE3、引擎4通过。完整回放100窗口无漏交，按真实速度回放首次约50秒、最大接收滞后约13.4ms。未接真实故障模型，未做移动/真实Wi-Fi新模式验收。

## 20260522_1019

### modification
- 将主循环延时从 20ms 降到 5ms，减少每轮音频定位后的额外等待时间。
- 将最小原始 RMS 门槛从 0.0060 降到 0.0030，让较弱声音更容易进入角度计算。
- 将 GCC-PHAT 稳定输出所需有效帧数从 3 降到 2，并将角度扩散容忍度从 28 度放宽到 40 度。

### Function usage
1. 重新编译并烧录工程。
2. 打开串口监视器，观察 `GCC angle` 和 `APP angle` 输出是否更快、更连续。
3. 如果出现误判或角度跳动，再适当提高 RMS 门槛或有效帧数。

## 20260618_2111

### modification
- 为 `main/main.c` 添加中文 Doxygen 风格注释，说明应用入口、音频任务、角度映射和 LED 显示流程。
- 为 `main/ws2812.h` 与 `main/ws2812.c` 添加中文 Doxygen 风格注释，说明灯带参数、初始化、像素设置、刷新、清屏和测试接口。
- 为 `components/calc/calc_direction.h` 添加中文 Doxygen 风格注释，说明公开宏、调试结构体字段和声源定位 API。
- 为 `components/calc/calc_direction.c` 添加中文 Doxygen 风格注释，说明 ES7210/I2S 初始化、采样读取、GCC-PHAT、有效性过滤和角度稳定滤波流程。
- 本轮只补充注释，不修改算法参数和执行逻辑。

### Function usage
1. 重新编译工程，确认中文注释不会影响构建。
2. 阅读 `calc_direction.c` 中 `calcAngle()` 的三层过滤注释，定位 `APP angle` 不输出时对应的无效条件。
3. 调整灵敏度时优先参考注释中的 RMS、GCC 峰值、峰值比、方向向量和角度窗口参数说明。

## 20260618_2155

### modification
- 新增 `angle_viewer.py` Python 图形上位机，用于读取串口输出的 `angle: xxx.x deg` 数据。
- 上位机使用 `tkinter` 绘制圆形表盘、角度刻度和实时指针，默认 0 度向右、90 度向上，逆时针增加。
- 支持串口号和波特率输入、串口列表刷新、连接/断开、最近串口行显示和角度文本显示。
- 增加“反向显示”选项，便于在 LED 编号或观察方向相反时快速翻转表盘指针。

### Function usage
1. 如未安装串口库，先执行 `python -m pip install pyserial`。
2. 运行 `python angle_viewer.py` 打开图形上位机。
3. 选择或输入串口号，例如 `COM5`，确认波特率，例如 `115200`，点击“连接”。
4. ESP32 持续输出 `angle: 208.0 deg` 格式数据后，表盘指针会自动更新。

## 20260622_1849

### modification
- 新增 Arduino 库标准入口文件 `library.properties` 和 `keywords.txt`。
- 新增 `src/AcousticEye.h`、`src/AcousticEye.cpp`，将原有 C 接口封装为 Arduino 可调用的 `AcousticEye` 类。
- 将 `components/calc/calc_direction.c/.h` 复制到 `src/`，并修正 ES7210 头文件路径和 FreeRTOS 依赖包含。
- 将 ES7210 驱动源码、头文件、寄存器定义和许可证复制到 `src/third_party/es7210/`。
- 新增 `examples/basic_direction/basic_direction.ino` Arduino 示例。
- 新增 `README_Arduino.md`，说明 Arduino 库目录和基本用法。

### Function usage
1. 将当前 `AcousticEye` 文件夹放入 Arduino 的 `libraries` 目录，或在 PlatformIO 中作为本地库引用。
2. 打开 `examples/basic_direction/basic_direction.ino`。
3. 选择 ESP32-S3 开发板并编译烧录。
4. 打开串口监视器，观察 `angle`、`direction` 和 `led` 下标输出。

## 20260622_1904

### modification
- 新增 `acoustic_eye_pins_t` / `AcousticEyePins` 引脚配置结构，包含 I2C、I2S 和板级使能 GPIO。
- 新增 `AcousticEye::begin(pins, threshold)`、`AcousticEye::setPins()`、`AcousticEye::defaultPins()` 接口。
- 将 `src/calc_direction.c` 中固定的 SDA、SCL、MCLK、BCLK、WS、DIN 和使能 GPIO 改为运行时配置读取。
- 保留原默认引脚和 `eye.begin(-2.7f)` 旧用法，兼容已有示例。
- 更新 `examples/basic_direction/basic_direction.ino` 和 `README_Arduino.md`，展示在 Arduino 代码里设置引脚。

### Function usage
1. 在 `.ino` 中创建 `AcousticEyePins pins = AcousticEye::defaultPins();`。
2. 按实际硬件修改 `pins.i2c_sda`、`pins.i2c_scl`、`pins.i2s_mclk`、`pins.i2s_bclk`、`pins.i2s_ws`、`pins.i2s_din`。
3. 如果没有板级使能脚，将 `pins.enable_gpio` 设为 `ACOUSTIC_EYE_GPIO_DISABLED`。
4. 调用 `eye.begin(pins, -2.7f)` 初始化。

## 20260622_1923

### modification
- 将 Arduino 库中的 ES7210 I2C 控制链路从旧 `driver/i2c.h` 驱动切换为 Arduino-ESP32 3.x / ESP-IDF 5 的 `driver/i2c_master.h` 新驱动。
- 删除 `i2c_param_config()`、`i2c_driver_install()`、`i2c_cmd_link_create()`、`i2c_master_cmd_begin()` 等旧 I2C API 使用。
- 在 `src/calc_direction.c` 中使用 `i2c_new_master_bus()` 和 `i2c_master_bus_add_device()` 创建 ES7210 I2C 设备。
- 在 `src/third_party/es7210/es7210.c` 中使用 `i2c_master_transmit()` 写 ES7210 寄存器。
- 更新 `README_Arduino.md`，说明库已适配 Arduino-ESP32 3.x / ESP-IDF 5 新 I2C 驱动。

### Function usage
1. 重新复制更新后的 `library.properties`、`src/`、`examples/` 到 Arduino 库目录。
2. 使用 Arduino-ESP32 3.x 内核重新编译烧录。
3. 如果使用过 `Wire.begin()`，先不要在示例中主动调用它，让 AcousticEye 自己创建 I2C master bus。
4. 打开串口监视器，确认不再出现 `driver_ng is not allowed to be used with this old driver`。

## 20260622_2011

### modification
- 同步用户在 IDF 源码中调整的 ES7210/I2S 默认引脚到 Arduino 库：I2C SDA=10、SCL=6，I2S MCLK=9、BCLK=5、WS=4、DIN=8，使能 GPIO=13。
- 同步声源定位通道映射和 Y 轴方向：`SSL_AXIS_Y_SIGN=1.0f`，左右/上下麦克风通道映射与 `components/calc/calc_direction.c` 保持一致。
- 在 `src/AcousticEye.h`、`src/AcousticEye.cpp`、`src/calc_direction.h` 和 ES7210 写寄存器入口补充规范中文 Doxygen 注释。
- 将板级音频使能 GPIO 提前到 ES7210 I2C 寄存器访问之前，避免芯片未上电时写 `ES7210_RESET_REG00` 失败。
- 增加 ES7210 I2C 初始化和寄存器写入失败日志，便于继续定位 `ESP_ERR_INVALID_STATE`、无 ACK 或引脚错误问题。
- 更新 `examples/basic_direction/basic_direction.ino` 和 `README_Arduino.md` 中的 Arduino 示例引脚。

### Function usage
1. 将当前工程中的 `library.properties`、`keywords.txt`、`src/`、`examples/`、`README_Arduino.md` 复制到 Arduino 的 `AcousticEye` 库目录。
2. Arduino 示例中使用 `AcousticEyePins pins = AcousticEye::defaultPins();`，按硬件确认 SDA/SCL/MCLK/BCLK/WS/DIN/enable GPIO 后调用 `eye.begin(pins, -2.7f)`。
3. 使用 Arduino-ESP32 3.x 内核重新编译烧录。
4. 如果仍报 ES7210 初始化失败，查看串口中新增的 `init ES7210 I2C` 和 `write reg failed` 日志，优先核对 I2C 引脚、ES7210 地址、供电/使能脚和板上上拉。

## 20260622_2026

### modification
- 调整 `src/calc_direction.c` 中 ES7210 I2C bus 初始化顺序，正常启动时直接调用 `i2c_new_master_bus()` 创建 bus。
- 仅当 `i2c_new_master_bus()` 返回 `ESP_ERR_INVALID_STATE` 时，才调用 `i2c_master_get_bus_handle()` 尝试复用已经存在的 I2C bus。
- 去掉正常启动路径中 `i2c_master_get_bus_handle()` 造成的误导性日志：`this port has not been initialized, please initialize it first`。
- 保留已有 I2C bus 被其他库初始化时的兼容兜底逻辑。

### Function usage
1. 重新复制更新后的 `src/` 到 Arduino `AcousticEye` 库目录。
2. Arduino 代码中继续使用 `eye.begin(pins, -2.7f)` 传入实际引脚配置。
3. 重新编译烧录后，正常启动时应不再出现 `this port has not been initialized` 这条误导性日志。

## 20260622_2036

### modification
- 扩展 `AcousticEye::ledIndex()`，新增 `reverse` 和 `ledOffset` 参数，用于校准 WS2812 灯环安装方向和 0 度对应灯珠位置。
- 更新 `examples/basic_direction/basic_direction.ino`，强制使用 `eye.begin(pins, -2.7f)`，并在初始化失败时停止运行。
- 示例增加 200 ms 间隔的调试输出，打印 `valid`、稳定角度、原始角度、最终角度、LED 下标、四通道 RMS 和无效原因标志。
- 示例去掉固定 `delay(5)`，减少 Arduino loop 对连续音频采样的额外等待。
- 更新 `README_Arduino.md`，说明 LED 反向和偏移校准方式，以及如何区分算法角度错误和 LED 映射错误。

### Function usage
1. 重新复制更新后的 `src/`、`examples/`、`README_Arduino.md` 到 Arduino `AcousticEye` 库目录。
2. 使用 `eye.begin(pins, -2.7f)` 初始化，确认 `pins.enable_gpio` 与实际硬件一致。
3. 灯环方向相反时调用 `eye.ledIndex(36, true, 0)`；若 0 度不对齐，通过第三个参数调整灯珠偏移。
4. 串口观察 `raw`、`final` 和 `rms`：若 `raw` 已经明显错误，优先检查麦克风物理方向和通道；若 `raw/final` 正常但灯错，调整 LED 映射参数。

## 20260622_2046

### modification
- 修复 `src/calc_direction.c` 中调试信息未刷新 `raw_levels[]` 的问题，Arduino 日志中的四通道 RMS 现在会显示真实值。
- 在 `calcAngle()` 开头重置本帧调试字段，避免弱声或提前返回时沿用上一帧 `raw`、`final` 和无效标志。
- 为角度稳定滤波增加大跳变抑制：已有稳定角度时，单帧超过 90 度的跳变先作为离群点处理，不写入稳定窗口。
- 连续 3 次出现一致的大幅新方向后，滤波器会接受为真实声源移动并重新建立稳定角度。
- Arduino 示例提高 RMS 打印精度到 7 位小数，并新增 `jump` 字段显示角度跳变或窗口离散被抑制。
- 更新 `README_Arduino.md` 和 `calc_direction.h` 中关于 `jump_unreliable` 的说明。

### Function usage
1. 重新复制更新后的 `src/`、`examples/`、`README_Arduino.md` 到 Arduino `AcousticEye` 库目录。
2. 重新烧录后观察串口 `rms` 是否不再全部显示 `0.0000`。
3. 若 `jump=1` 且 `final` 仍稳定，说明离群角度已被抑制；若 `jump=1` 连续出现且最终切换角度，说明声源发生了真实大幅移动。
4. 若 `rms` 某一路明显小很多或接近 0，优先检查该麦克风通道、焊接或 ES7210 槽位映射。

## 20260622_2058

### modification
- 重构 `src/calc_direction.c` 中角度稳定滤波流程：未产生稳定角前使用窗口建立初值，产生稳定角后直接围绕稳定角跟踪。
- 已稳定状态下不再把新 `raw` 角度写入旧窗口，避免旧窗口中的 90/180/270 度离群值继续污染正常角度。
- 将单帧大跳变待确认阈值收紧为 45 度，超过阈值的新方向需要连续 3 次一致才会被接受。
- 初始窗口离散过大时清理旧窗口，只保留当前帧重新开始，避免一直卡在 `final=-1`。

### Function usage
1. 重新复制更新后的 `src/` 到 Arduino `AcousticEye` 库目录。
2. 重新烧录后同一声源位置下，接近稳定角的 `raw` 应持续更新 `final`，不应再因为旧离群窗口出现 `raw` 接近但 `final=-1`。
3. 若声源确实移动很大，`jump=1` 会先保持旧角度，连续确认后再切换到新方向。

## 20260623_1020

### modification
- 将 Arduino 封装改为 IDF 风格后台音频任务模型：`begin()` 内部创建 FreeRTOS 任务连续执行 `i2s_read_mics()` 和 `calcAngle()`。
- 新增 `AcousticEye::available()`，用于在 Arduino `loop()` 中查询后台任务最近一次是否得到有效稳定角度。
- 将 `AcousticEye::update()` 改为兼容旧代码的轮询接口，不再直接读取 I2S 或执行定位计算。
- 使用 FreeRTOS 互斥锁保护角度、RMS 和调试信息缓存，避免后台任务和 Arduino `loop()` 同时读写结果。
- `rawLevel()`、`rawLevels()`、`debugInfo()` 改为读取后台任务缓存，减少显示层对音频采样的干扰。
- 更新 `examples/basic_direction/basic_direction.ino` 和 `README_Arduino.md`，示例改为 `eye.available()` 读取结果。
- 更新 `keywords.txt`，增加 `available` 关键字。

### Function usage
1. 重新复制更新后的 `src/`、`examples/`、`README_Arduino.md`、`keywords.txt` 到 Arduino `AcousticEye` 库目录。
2. Arduino `setup()` 中调用 `eye.begin(pins, -2.7f)` 后，库会自动启动后台音频任务。
3. Arduino `loop()` 中使用 `eye.available()` 判断是否有有效角度，再用 `eye.angle()`、`eye.debugInfo()` 或 `eye.ledIndex()` 读取缓存结果。
4. 不要在 `loop()` 中直接调用底层 `i2s_read_mics()` 或 `calcAngle()`，避免破坏后台任务的连续采样节奏。

## 20260623_1034

### modification
- 将 `src/calc_direction.c` 的角度稳定滤波恢复为 IDF 原工程逻辑，去掉 Arduino 版新增的 `ANGLE_JUMP_*` 跳变确认阈值。
- 删除 `gcc_angle_filter_t` 中的 `pending_jump_angle` 和 `pending_jump_count` 状态，避免滤波器把 0/180 度附近的错误跳变锁定为稳定方向。
- 保留 Arduino 库已有的后台采样任务、I2C/I2S 引脚配置接口和调试输出接口，本轮不改硬件初始化流程。

### Function usage
1. 重新复制更新后的 `src/` 到 Arduino `AcousticEye` 库目录。
2. 重新烧录后观察同一声源位置的 `raw` 和 `final`：如果 `raw` 仍在 0/180 度之间大幅跳变，下一步应检查 I2S 槽位/麦克风通道映射，而不是继续调滤波。
3. 此版本中 `jump` 调试字段不再参与算法决策，主要以 `raw`、`final`、`rms`、`cd/lc/wp/wa` 判断定位问题。

## 20260928_2203

### modification
在**不改变声源定位任何参数与效果**的前提下新增四麦录音增强功能：
- 新增 `components/audio_enhance/`：利用定位的 GCC-PHAT 时延（delay_ew/delay_ns）做 512 点 FFT 频域延时求和波束成形（时延按阵列中心对称分配 ±delay/2，分数时延移相），50% 重叠 Hann 分析/重叠相加合成保证帧间无缝（无撕裂）；维纳谱减降噪；输出端慢速 AGC + 峰值保护（不削顶）。所有调音旋钮在 `audio_enhance.c` 顶部宏。
- 新增 `components/usb_stream/`：A5 5A 帧协议（seq u16 + type + len u16 + payload，type 1=PCM/2=开始/3=结束/4=日志）经 USB-Serial/JTAG（USB_SLAVE Micro-B 口）发 PC；独立后台发送任务 + 缓冲队列，PC 读取不及时时丢帧计数而不阻塞采样任务。
- `main.c`：KEY0（GPIO0，53ms 消抖）按下切换录音，录音中 LED35 蓝灯指示；定位显示逻辑原样保留；录音与定位共用 audio_task。
- `calc_direction.c` 仅两处改动（定位算法参数全部未动）：①`prepareWindow` 旋转因子表改为 512 点一张表同时服务 256 点 GCC 与 512 点波束 FFT（256 点 FFT 结果不变）；②移除 calcAngle 内 4 处 10ms 延时与主循环 20ms 延时，改由阻塞式 I2S 读按 5.33ms/帧节流，防止 DMA 溢出丢帧。
- `sdkconfig`：关闭 secondary USB-Serial-JTAG console（日志只在 CH340 口，USB_SLAVE 口只跑数据流）。
- 新增 `tools/record_wav.py`：PC 端接收数据流，每次录音片段落盘一个 48kHz/16bit 单声道 WAV 到项目 `recordings/` 文件夹，打印设备日志与丢帧统计，支持自动寻找 USB-JTAG 串口。
- 新增 `tools/build_wrapper.py`：命令行构建包装（去 MSYSTEM 变量、注入 IDF_PYTHON_ENV_PATH 与工具链 PATH）。

### Function usage
1. 命令行编译：`python tools/build_wrapper.py build`；烧录用 VSCode ESP-IDF 扩展（CH340 口，COM 号不固定）。
2. 接线：USB_C（Type-C）接日志/烧录，USB_SLAVE（Micro-B）必须接 PC（数据流走原生 USB）。
3. PC 端运行 `python tools/record_wav.py`（自动找口，或指定 COM 号）。
4. 设备按 KEY0（BOOT 键）开始录音（LED35 蓝灯亮），再按一次停止；每次录音生成一个 WAV 存于 `recordings/`。
5. 只插 USB_SLAVE 也能在脚本窗口看到 `diag: rec/drop/tx_fail/usb` 诊断：drop 增长=PC 没在读，usb=0=枚举失败或接错口。

### 音质调优要点（勿回退）
- 维纳噪声谱只在“四通道平均 RMS < 0.002”的安静帧更新，绝不按角度有效性更新——否则角度滤波不稳时会把音乐学进噪声模型，输出整段静音。
- 波束指向只在角度有效且无 low_confidence/weak_peak/clipped_delay 标志的高置信帧更新（EMA=0.3），连续 50 帧无效后按 0.95/帧回零退化为正向求和，防止反射锁向造成梳状滤波失真。
- 维纳参数温和：过减 1.0、增益下限 0.25、攻击 0.25；AGC 慢速：目标 RMS 0.6 满幅、增益 0.5~6.0、EMA 0.02，静音帧不更新增益。
- esp-dsp 旋转因子表只能初始化一次，audio_enhance_init 必须在 prepareWindow 之后。

## 20260928_2230

### modification
- 修正声源定位恒定 180° 偏差：交换 `calc_direction.c` 中 X/Y 两轴麦克风对的 A/B 定义（MIC_X_A↔MIC_X_B、MIC_Y_A↔MIC_Y_B），两轴时延同时取反、角度恰好旋转 180°。getCalcDebugInfo 的 delay_ew/delay_ns 随之一并反号，录音波束指向与定位显示保持一致。
- 背景：项目重新拷贝后从 IDF 5.3.4 迁到 5.5.4 重建，实测定位角度恒定偏 180°（两轴时延反号）。此改动只做方向校准，不改变定位算法的任何参数与行为。

### Function usage
1. 重新编译烧录后，用已知方位的音源验证：音源在正前（90°）、正左（180°）、正后（270°）时应分别对应显示 front/left/back。
2. 若仍偏 180°，说明本机硬件接线与本次校准前提相反，把 MIC_X_A/MIC_X_B、MIC_Y_A/MIC_Y_B 再换回来即可。
3. 录音模式下 LED 方向与录音波束指向一致，验证录音增强音质时可直接观察 LED 指示方向。

## 20260928_2300

### modification
- 修复 PC 端收不到任何音频帧的问题：`usb_stream.c` 的 TX 缓冲区从 512 增大到 1024。原因：IDF 的 `usb_serial_jtag_write_bytes` 会把整帧一次性放入内部环形缓冲区，原缓冲区（512B）小于最大帧（7 字节头 + 512 字节负载 = 519B），每次写入都等到 100ms 超时后整帧丢弃；录音时 PCM 帧占满缓冲池还会连带丢弃日志帧，PC 端表现为一帧都收不到、`drop=0` 一直 idle。
- 修复 `usb_stream.c` 的 `rx_buffer_size=64` 导致驱动安装失败（IDF 5.5 校验要求 >64，等于 64 返回 ESP_ERR_INVALID_ARG，之后每次写入都返回 0，一帧都发不出）——改为 256。
- `record_wav.py` 加固：收到首个数据帧时打印链路正常提示；超过 8 秒无数据打印接线检查提示；串口读取出错（设备重启后旧句柄失效）时自动重开串口恢复。
- 修复单帧超预算导致 I2S 溢出、主循环空转失控：方向灯与录音蓝灯合并为每帧一次 `ws2812_show()`（render_leds）；`i2s_read_mics` 改为返回成功/失败，读帧失败跳过本帧并短暂等待。

### Function usage
1. 重新编译烧录固件，PC 端重新运行 `python tools/record_wav.py`。
2. 启动后应看到 `[ok] 收到设备数据帧，链路正常` 与每秒一条 `[log] diag: ...`。
3. 仍无数据时看 VSCode 串口监视器（CH340 口）里的 `diag:` 行：`usb=0` 表示 USB 未枚举（检查 Micro-B 线/口），`tx_fail` 持续增长表示 PC 端没在读。

## 20260929_0030

### modification
- 修复录音增强输出为数字静音的问题（根因排查耗时最长的一处）：S3 上 ESP-DSP 的 FFT 分派无条件选中 `dsps_fft2r_fc32_aes3_` 汇编内核（`dsps_fft2r_platform.h` 对 ESP32S3 强制 `aes3_enabled=1`，与 CONFIG_DSP_OPTIMIZED 无关），该内核使用 `ee.ldf.64/ee.stf.64` 向量访存，要求缓冲区 8/16 字节对齐；普通静态 float 数组只保证 4 字节对齐，S3 上未对齐 EE 访问不报错、静默按对齐边界读写错位数据，FFT 输出出现 4e21 量级垃圾值 → 功率谱 inf → 维纳增益 NaN → 输出钳制为 0（表现为录音整段静音、每秒诊断 `out=0.00000`）。修复：`audio_enhance.c` 与 `calc_direction.c` 中所有 FFT 数据缓冲区加 `__attribute__((aligned(16)))`。
- 还原 09-28 的通道交换（MIC_X_A/B、MIC_Y_A/B 改回原始定义）：09-28 的 180° 偏差事后查明同样来自未对齐 FFT 的假象，FFT 对齐修复后真实时延恢复，交换补偿变成多余偏差。
- 关键诊断方法（保留记录）：给增强模块加逐级诊断字段（FFT 输出峰值/DC bin 虚部/维纳增益/栈余量），设备端 FFT 自检（已知正弦→bin 峰值）证明 FFT 本身正确、问题只出现在静态缓冲区路径上。
- 清理全部临时诊断代码，`diag:` 行保留 fps/mic/out/agc 供日常观察。
- 音质自测结果：1kHz 测试音 THD≈0.4%（2 次谐波 -48dB）、零削顶、输出 RMS≈0.6 满幅、fps 稳定 187、无丢帧。

### Function usage
1. 重新编译烧录后，`python tools/record_wav.py` + KEY0 录音。
2. 每秒诊断：`fps` 应稳定在 187 左右（异常升高说明 I2S 溢出）；`mic`/`out` 为增强前后音量，`out` 持续 0.00000 说明增强链路异常；`agc` 为自动增益。
3. 音质不满意时调 `audio_enhance.c` 顶部宏：维纳过减/增益下限/AGC 目标与增益范围。

## 20260929_0110

### modification
- 听感调音：AGC 目标 RMS 从 0.6 降到 0.25（-12dBFS）。0.6 是链路修复前调出来的旧值，修复后峰值频繁触 0.98 限幅器导致听感发炸；0.25 给峰值留约 12dB 余量，音乐/语音不再被压着削。
- 后续若用户觉得音量偏小，可在 0.25~0.40 之间微调 ENH_AGC_TARGET_RMS。

## 20260929_1340

### modification
- 修复录音“炸”（波形撕裂）的根因，共三处：
  1. `render_leds()` 原用 `ws2812_clear()` 清屏——led_strip 组件的 RMT 后端 clear 实现**内部会调用 refresh()**，与随后的 show() 叠加成每帧两次 RMT 传输（约 2.7ms）。改为逐像素写 0 只清缓冲，整帧仅一次 show()。
  2. 方向灯渲染限频到每 2 帧一次（约 93Hz，视觉无差别）。
  3. 编译器优化从 -Og（Debug）改为 -Os（Size）：所有 C 代码提速约 2 倍（定位 2.0→1.4ms、增强 2.8→2.3ms），单帧处理从 8.3ms 降到 4.9ms，回到 5.33ms 帧预算内，I2S 不再溢出。
- 效果：有声音时 fps 恢复 187~188，录音大跳变从 240/s 降到 0/s（无撕裂）。
- 另保留 09-28 加的波束稳定确认（同一方向连续 15 帧才更新波束）与波束时延上限 ±4 采样，防止反射锁向造成梳状滤波。

### Function usage
1. 烧录后 `python tools/record_wav.py` + KEY0 录音，`diag:` 行 fps 应稳定在 187~188（若掉到 120 左右说明单帧处理又超预算）。
2. 若再报发炸：先看 fps 是否低于 187（溢出撕裂），再看 AGC 目标是否过高。

## 20260929_1700

### modification
- 修复“嘶嘶”声（用户对两段音乐录音的反馈）：①维纳增益下限改为随频率递减——4kHz 以下保持 0.25，4~8kHz 线性过渡，8kHz 以上降到 0.04。音乐高频（能量高于噪声谱）增益不受影响，纯噪声的高频段额外压制约 16dB。②AGC 更新门限从 0.004 提高到 0.02：静音段增强输出（含嘶嘶）不再把增益往上顶，避免嘶嘶泵动。
- 旋钮：ENH_WIENER_FLOOR_HF（0.04，越小高频越干净）、ENH_AGC_UPDATE_RMS（0.02，越高越不容易泵噪声）。

## 20260929_1730

### modification
- 回退 17:00 的高频段增益底（0.04 过激产生“音乐噪声”——用户反馈恒定微弱沙沙音，是维纳增益在"全压/不压"之间逐帧跳变的时间-频率碎片伪影，谱减法典型副作用）。
- 新方案：维纳增益底恢复统一 0.25（此前验证无伪影），高频噪声改由输出端**恒定一阶低通滚降**处理（-3dB @8kHz、-6dB/倍频程，状态跨帧连续，放在 OLA 之后、AGC 之前）。恒定滤波是线性时不变操作，不会产生伪影，代价是音乐高频也一并滚降（可接受）。
- 旋钮：ENH_HF_SHELF_FC_HZ（8000，越大高频保留越多、嘶嘶越明显；6000~12000 可调）。

## 20260930_0010

### modification
- 找到并修复沙沙的真正来源：**LED RMT 刷新的电流尖峰被麦克风拾入**。静音录音频谱分析发现精确的 93.75Hz（=每 2 帧一次渲染）谐波族谱线（93.75/187.5/281.25/375/562.5/750Hz），修复后谱线消失、全频噪声底下降 3~10 倍。
- 修复：方向灯改为**只在方向真正变化时渲染**（WS2812 锁存显示，不需要周期性重刷）；录音状态切换与 50 帧清灯路径保持原样。静态显示时 RMT 传输次数降到接近零，顺带进一步降低单帧处理预算压力。
- 验证：修复前 93.75Hz 谱线 29~50，修复后 0.5~6（噪声散布）；1kHz 噪声底 8.3→1.1、8kHz 0.82→0.10。

## 20260930_2100

### modification
- 沙沙在**音乐播放时仍存在**的续修：音乐使定位方向频繁变化，"只在变化时渲染"仍会高频触发 RMT 传输。追加两招：①渲染强制限频——最快每 500ms 一次（`LED_RENDER_INTERVAL_US`），期间变化先记 dirty、到点补刷；②灯珠降亮度——方向灯 255→80、录音蓝灯 255→120，电流尖峰幅度降约 3 倍。
- 实测（音乐测试）：串扰谱线 375Hz 从 361→20、750Hz 从 822→5.7，埋入音乐电平下约 50dB，不可闻。
- 顺手修复：`components/audio_enhance/` 目录误入的旧版 usb_stream.h/.c（9-27 版本）遮蔽正式头文件导致编译失败，已删除；main.c 整体重写为干净版本。

## 20260930_2150

### modification
- 人声"每个字都有斯斯声"的修复尝试：禁用录音波束指向。用户试听后反馈出现新问题，**该改动已回退**（波束恢复：steering_ok = steer_raw && votes>=15）。

## 20260930_2210

### modification
- 回退波束禁用后用户反馈"感觉很好，仅偶尔轻微嘶嘶"。分析其最新录音：18.8s 内仅有 4 处高频瞬态，波形平滑自然（歌曲自身齿音/镲片）。
- 尝试新增去齿音（高频瞬时限幅器）：用户反馈"高音仍有斯斯"，且频谱分析显示持续高音的谐波出现裙边（瞬时增益随音符调制的风险），**已移除**——链路由该模块回退到用户认可的"感觉很好"状态。
- 结论：高音上的斯斯与音源强相关（手机小扬声器在持续高音上的失真/齿音是常见现象），链路端能做的已到合理边界；录制同曲目降音量对比可进一步确认。

## 20260623_1106

### modification
- 在 `src/calc_direction.c` 中新增 24 种四路 TDM 槽位映射表，`setChannelMapId()` 现在会真实改变逻辑麦克风通道读取的槽位顺序。
- 切换通道映射后通过音频任务重置角度滤波器，避免旧映射下的稳定角度污染新映射结果。
- 在 `debugInfo` 中填充当前 `channel_map_id`、`channel_map_count`、`channel_map[]`、轴对信息，便于串口判断当前测试的是哪一种映射。
- 在 Arduino 封装中新增 `setChannelMapId()`、`channelMapId()`、`channelMapCount()` 接口，并同步更新 `keywords.txt`。
- 更新 `examples/basic_direction/basic_direction.ino`，增加 `CHANNEL_MAP_ID`，并打印 `map`、`delay`、`axis`、`peak` 诊断字段。
- 更新 `README_Arduino.md`，说明固定声源时如何扫描 0~23 的 TDM 槽位映射。

### Function usage
1. 重新复制更新后的 `src/`、`examples/`、`README_Arduino.md`、`keywords.txt` 到 Arduino `AcousticEye` 库目录。
2. 打开 `examples/basic_direction/basic_direction.ino`，固定音源不动，只修改 `CHANNEL_MAP_ID` 从 0 逐个试到 23。
3. 每个映射至少观察 5~10 秒，优先选择 `raw`、`delay`、`axis` 都稳定且 `cd/lc/wa/wp` 较少出现的映射。
4. 找到稳定映射后，把该编号固定到你的正式 Arduino 程序中：`eye.setChannelMapId(编号);`。

## 20261126_BOOT待机简化

### modification
- 移除BOOT开始前的板端定位、增强、角度日志和方向灯更新。待机只排空I2S、处理按键/主机命令及轻量心跳，BOOT开始后才进入声音处理。
- 按键扫描移到音频处理前；停止后不再处理本帧，清除旧方向和故障灯。待机收到旧模型的非零灯掩码按零处理。
- 每次开始重置角度滤波、时延投票、角度输出计时；兼容单路模式同时重置增强历史和低通状态，FFT只初始化一次。
- 保留隐藏的 `diag: standby` 心跳，防止Wi-Fi接收器在等待BOOT时触发5秒无数据超时。
- 修复Wi-Fi发送拥塞时停止通知/AE1确认可能被普通音频挤掉的问题：缓冲池由6份增至10份，4份预留控制帧；普通音频最多占6份，仍不阻塞采样。
- 新增 `tools/check_boot_standby.py` 硬件状态检查，不保存音频、不伪造模型结果，退出后命令板子停止。

### validation
- ESP-IDF默认多声源固件编译通过，并通过COM5只烧录应用分区，Flash哈希校验成功；未擦除Wi-Fi配置。
- 单路模式main.c单独编译通过；PC端76项回归测试通过。
- USB实机两轮主机REC启停：待机无音频/角度，开始均从采样0进入，停止后只保留心跳。
- Wi-Fi实机两轮启停及每段7秒待机通过，未触发5秒空闲断连，停止确认恢复；**本次无线录音仍测到采样丢失，不应当作音频连续性验收通过**。两段约2秒检查分别记录55808/59136个缺失采样点，报告见 `build/boot_standby_wifi.json`；USB对应检查无缺失。
- 测试使用与BOOT共用的REC状态切换，不代表已人工按下实体BOOT或完成定位精度验收。

## 20261126_连续声音录不完整修复

### modification
- 检查用户刚才录音，最新会话47个事件均以data_gap结束；原事件逻辑遇到一帧网络缺失就结束，造成约1秒的小片段。
- 事件缺帧默认容忍0.35秒，短缺口保留事件和采样时钟、累计missing_samples，不计声音证据，也不冒充安静；长缺失仍明确收尾。持续声按10秒分文件，不停止监测。
- TCP发送窗口32768字节；启用本机R8 Octal PSRAM，发送池1024帧（约2.1 MB/5.4秒，4帧留控制），未找到外部内存时回退内部RAM24帧。后台最多4帧合并，发送短超时有界重试；Wi-Fi断线停止监测。
- 类型7为四通道PCM16二阶差分无损传输，不划算时退回原类型5。PC校验及逐位还原后再进入原有定位/增强/模型交接，采样率、位深和通道数不变。
- Windows接收端增加约30毫秒无回包KEEPALIVE促进TCP确认，与其他命令串行写入，不改系统网络设置。
- PC丢弃BOOT开始标记之前的残留RAW，避免重连生成很短的旧声音会话。
- 新增check_recording_capture.py，用实际无线收音、GCC-PHAT、增强和事件流程做可复查测试；不模拟故障模型。

### validation
- 固件从D盘编译并通过COM5烧录应用分区、哈希校验成功，Wi-Fi配网保留；PING验证PSRAM池1024帧已启用。
- 降低音量回放用户已有片段，实机连续48.0427秒收音，未检测到采样缺失；接收耗时48.0813秒，最大相对接收延迟约1.86秒，存在瞬时积压但本轮没有持续累积。
- 实际增强WAV分成10秒等片段，未出现data_gap关闭；持续声源的10秒分段相互衔接。源编号是轨迹，不表示本轮验证了多个独立真人。
- 测试目录：recordings/managed/20261126_205148_929726_capture_check；其中capture_check.json保留采样、延迟和传输统计。原用户录音不改动；丢失的数据不能从短片段中补回。
- 短缺帧、确认累计、安静计时、旧RAW过滤、无损编码极值/异常包及并发写入均有回归测试。此检查不代表任意网络下都零丢帧，也不替代实体BOOT和真实故障模型验收。

## 20261126_方向抑制候选检查（尚未验收）

### modification
- 用户要求移动双声源分别增强并相互抑制，不接受固定位置标定。PCA/AuxIVA 初版串音减少但仍不够；长窗版与四麦 OverIVA 被反馈没有改善或更差，均不采用。未通过的实时 OverIVA 草稿归档至 `.migration/spatial_separation_rejected.py`。
- 新增可选目标保真 LCMV：动态跟随 GCC-PHAT 角度，约束目标单位响应、其他跟踪方向零响应和目标角度一阶导数；按协方差持续更新，权重上限通过向延时求和混合实现。此候选没有启用维纳增益。
- `directional_config.json` 保持 `mode: geometric`，日常入口继续原版；新候选尚未通过试听，不作为质量问题已修复。未重新烧录固件。
- 事件预录、延迟尾部刷新、声源元数据和模型窗口支持可选分析窗；记录增强方法、版本、算法延迟和就绪比例。BOOT、Wi-Fi及真实故障模型对接规则保留。

### validation
- 95 项回归检查通过；类名整理及目标响应回退后，8 项相关检查再次通过。合成测试覆盖理想方向目标保真、另一方向抑制、移动角度、低频权重限制、静音、两路完整采样长度及预录时钟，不能代表真实房间听感。
- 用用户 `20261126_210235_124581` 的四麦原始数据重放：16.485 秒数据处理约 10.77 秒；平均每帧约 3.47 ms，99 分位约 4.48 ms，单次音频步长 5.33 ms。未做本轮实时无线吞吐验收。
- 两路候选均未出现 PCM 满幅削波；原始四麦通道电平约 -32.8/-31.9/-31.3/-32.6 dBFS，没有全零或完全重复通道。不能据此排除阵列几何、频响、混响或方向估计误差。
- 同一时间 4–8 秒生成 `ab_direction_1.wav`、`ab_direction_2.wav`（前4秒原版、0.3秒停顿、后4秒候选，仅对比文件匹配RMS）。文件位于 `.migration/directional_comparison/`；听感仍待用户反馈。
- 当前无独立声源参考，未声称实测串音抑制达到任何 dB 指标。详见 `docs/directional_validation.md`。

## 20261126_用户双音乐录音离线对比

- 用户要求不抢录音进程；后续未连接板子，未启停其 Wi-Fi 接收器。读取用户自行 BOOT 停止的 `20261126_221922_494372`（44.4747 秒、日志缺帧 0），离线分析进程设为低于正常优先级。
- 原版第二方向出现多次断轨换号，整轮共有 5 个轨迹编号，不代表 5 个真实声源。28–36 秒选取 1/5 号完整区间，原版取实际保存事件 WAV，候选重放同一原始四麦数据；同一检测时刻转向角一致。
- 对比文件及报告位于 `.migration/directional_comparison/20261126_221922_494372/`。两路 AB 各为原版8秒、停顿0.3秒、候选8秒，预览匹配音量。另存原版、未匹配候选及单麦混合参考；7 个 WAV 时长/格式检查通过。
- 输出相干度代理降低，但无独立音乐参考，不能据此宣称串音抑制或目标保真已达标；默认仍为 `geometric`。本轮未修改实时处理代码或固件。

## 20261127_GitHub开源后端与方向漏检跟踪修正

- 核对 ODAS、ssspy、pyroomacoustics 公开仓库和许可证。ODAS 是定位/跟踪/分离完整 C 工程，MIT，但当前构建依赖 ALSA/PulseAudio 等；未在本机声称跑通。选择纯 Python 算法库 ssspy 0.2.0（Apache-2.0）接入可选离线后端。
- 新增 `tools/ssspy_backend.py`、`tools/compare_separation_backend.py`、固定版本依赖文件及独立 Python 3.12 环境 `.venv-separation`。调用上游 cACGMM，GCC 方向初始化，当前块学习空间统计，随后 RTF-MVDR；无需固定标定，不用预训练人声模型。默认 guarded 与显式实验 learned 策略分开；后者在平稳/移动例中有已知误削风险，未启用为日常增强。
- 修正方向候选漏检但输出仍有强独立声音证据时直接删轨的问题：几何漏检容忍最多4秒，无近期证据仍为原2秒；无歧义情况支持较大初始角度偏差纠正。超过0.2秒未重新测量的方向标记 held/年龄，并在终端提示“方向待更新”，活动显示仍由声音证据判断。
- 用户44.4747秒录音离线重放：编号从5减至2，但第二方向最长3.8453秒未更新，不能将编号稳定称为定位缺口消失。未连接板子、启停用户进程或烧录固件。
- 原有及新增跟踪检查共99项通过；可选后端6项检查在独立环境通过，包含采样时钟、源顺序、静音、运动合成例和调制混响合成例。其余环境运行全测试时可选后端测试会跳过。
- 本轮双音乐8秒片段用新后端处理约7.2秒，候选无满幅削波。结果在 `.migration/directional_comparison/github_music/`，AB文件前8秒原版、0.3秒停顿、后8秒候选，只对预览匹配RMS。输出相干度代理明显降低，但无独立源参考和用户试听结论，未声称实际串音抑制达标；尚未接入实时收包线程。
- 使用、边界及复现命令见 `docs/opensource_separation.md`。日常增强 `directional_config.json` 仍为 geometric；跟踪代码修正将在接收器下次正常启动时生效，不主动重启用户进程。

## 20261127_新录音完整离线分离

- 读取用户自行完成的 `20261127_172739_918652`：37.1787秒、BOOT停止、日志缺帧0、原始四麦无满幅削波。当前进程无 --wifi，实际为USB且max_sources=3，不将此轮当作Wi-Fi验证。
- 两条主轨迹1/2及事件WAV全程连续，另有两条约2秒的短暂候选；本轮未改动接收器进程、连接设备、切换配置或烧录。
- 使用已接入的ssspy 0.2.0学习策略，先比较16–24秒，再处理完整37.1787秒。输出位于 `.migration/directional_comparison/20261127_172739_918652/`；`full/source_001_ssspy.wav`、`full/source_002_ssspy.wav`为完整单路候选，短AB文件在父目录。
- 全段处理约32.03秒；格式、完整采样长度及满幅削波检查通过。全段输出相干度代理由0.2587降至0.02315，不能据此宣称实际抑制达标或目标未被误削。用户听感结论待补，日常增强仍为geometric。

## 20261127_Wi-Fi接收停止排查

- 复现旧配置10.90.58.150认证握手5秒超时；当前电脑在同名“无风”热点10.34.115.0/24，旧地址被系统路由至tun0。不能仅凭TCP connect返回成功就认为ESP32已连通。
- 局域网邻居MAC与USB设备序列号一致，定位当前板子10.34.115.150；通过AE1认证和PING确认configured=1、reason=0、SSID无风、buffers=1024。只更新wifi_config.local.json的host，保留密码及认证密钥，不改VPN或系统路由。
- 连续8.15秒待机检查收到8个待机心跳、PING成功、无RAW/START帧，没有启动录音。诊断报告为recordings/.diagnostics/wifi_connection_check.json，不含认证密钥。未占用用户USB串口；用户自行关闭了原USB窗口。
- SocketDevice现在区分TCP连接失败与认证握手超时，显示目标地址、USB刷新IP和VPN/设备互访排查提示。接收器异常退出保存最后错误至recordings/.diagnostics/receiver_last_error.json，避免控制台只有“停止”难以定位。
- 新增两项连接/握手超时检查，验证关闭失败socket且不将认证密钥写入错误消息；Wi-Fi相关14项检查通过。本轮未烧录、未改声源增强默认配置，也未执行持续录音吞吐验收。

## 20261128_固定双源Wi-Fi录音检查与目标误削修正

- 用户确认最新 `20261127_235838_645996` 两路全程发声且固定；实际Wi-Fi采集46.4693秒、BOOT停止、结束日志和原始缓存无缺帧，四麦PCM16无满幅削波。两主轨迹/事件文件连续，但第一路活动仅21.53%、第二路68.08%，16–24秒还有明显错误方向漂移。
- 原维纳后滤频带中位增益约-10到-12dB，持续弱目标被误削，之后按压低电平执行活动门限。新增wiener_enabled布尔配置，日常JSON默认false；保留空间分路权重，不降低活动门限、不加AGC、不启用未验收的盲分离/LCMV/ssspy候选。
- 根配置新版本标记regularized_spatial_beamformer、version2，并在帧元数据标记wiener_enabled=false，事件和模型窗口沿用实际方法/版本。直接旧API未传directional_config时保留兼容行为。
- 同数据离线重放：活动比例改善到58.26%/89.89%，仍不达标，定位漂移尚未解决。修正版完整两路和AB位于 `.migration/directional_comparison/20261127_235838_645996/without_wiener/`。AB两半只加相同预览增益、不分别匹配RMS；不能将音量恢复当作串音改善。
- 原有回归检查通过（可选ssspy环境检查跳过）；新增污染噪声估计下目标增益/方向抑制检查及第二路停声退出检查通过。未修改运行中的接收器或连接设备，新默认下次正常启动生效；未重新烧录。


## 2026-11-28 完整 ODAS 引擎

下载并固定introlab/odas，完成Windows本地构建（152份非I/O核心C文件与上游一致），接入原生SRP-PHAT-HSDA/Kalman/DGSS。日常start_wifi_recording.cmd切换--engine odas，保留legacy入口；ESP传原始四麦，PC执行处理，BOOT规则不变。Session支持异步时钟、停止排空及准确缺帧标记，模型/事件记录实际方法。修正异步空回调误报静音与单路停声概率尖峰；故障LED随活动消失清除，迟到结果仅保存。新多源固件取消录音中的板端单方向计算，构建通过未烧录，旧固件格式仍兼容。本次未连接板子或启停旧接收器。真实音乐分离质量尚待下一轮验收，近水平搜索与后滤限制见docs/odas_system.md。


## 2026-11-29 后台学习分离、流程说明与声谱界面

新增LearnedEngine后台初始学习和6秒热更新，初始收集18秒、有界输入队列60秒；ILRMA分离，ODAS新鲜定位校验LED。BOOT停止在后台收尾、旧场控制权限隔离，避免堵住收包或干扰新场灯。模型发布/待返回队列128/256并严格检查超限，原始缓存120秒覆盖延迟。默认Wi-Fi入口切换，旧ODAS另存；未启停原接收器或连接板子。新增每场processing_manifest.json、最近2秒预览、本机波形/频谱/时频图，以及docs/signal_processing_pipeline.md与docs/audio_visualization.md。回放模型窗口100个完整发布、收包循环最大滞后约21ms；移动与真实故障模型仍待验收。
