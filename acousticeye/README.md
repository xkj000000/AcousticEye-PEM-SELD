# AcousticEye 声源定位与录音

项目位于 `D:\AcousticEye`。根目录已精简，日常只需要三个CMD：

| 文件 | 用途 |
| --- | --- |
| [start_wifi_recording.cmd](start_wifi_recording.cmd) | 日常录音、定位、分离和保存；连接后按BOOT开始/停止 |
| [configure_wifi.cmd](configure_wifi.cmd) | 第一次配置或更换Wi-Fi；成功后自动打开上面的录音入口 |
| [start_audio_visualization.cmd](start_audio_visualization.cmd) | 查看已有或正在处理的声音波形、频谱和声谱图 |

也可直接打开根目录的“使用说明.txt”。旧USB、旧ODAS、早期算法及重复Start脚本已删除。构建/离线工具移至 [tools/maintenance](tools/maintenance/README.md)，日常无需打开。

声谱界面已更新：默认实时监测每0.5秒检查并自动跟随新场次，显示学习进度、两路独立声谱及处理积压；“录音回看”可选同一时间区间对照。刷新优化不改变分离参数，首次增强输出仍有缓冲等待。[操作与验证](docs/audio_visualization.md)。

电脑与ESP32连接同一热点/路由器。正常关闭旧接收器后再打开录音入口，等待连接成功，按BOOT开始，再按一次停止保存。USB日常可只负责供电；首次/更换网络通过USB配网。连接成功不会自动录音，BOOT开始前不做定位或增强。

当前默认：ESP32传48kHz/PCM16同步原始四麦，电脑用ODAS的SRP-PHAT/Kalman定位、NARA-WPE去混响、ssspy ILRMA分离两路声音。首次采集18秒后开始学习，本机首次增强输出约50秒，期间原始声音持续采集。之后每6秒滚动更新，仍有缓冲延迟；快速移动和任意位置尚未验收。

录音保存在 `recordings/managed/<本场日期_时间>/sound_events/`，每路单独WAV和JSON，持续声音每10秒分文件。模型输入在同场 `handoff/audio/` 与 `handoff/requests/`，默认48kHz/16位单声道、2秒窗/1秒步长。第二阶段真实故障模型尚未接入，未返回结果不判为正常。

- [完整处理流程、每一步存放与调用](docs/signal_processing_pipeline.md)
- [Wi-Fi配置与连接](docs/wifi_setup.md)
- [波形、频谱与声谱使用](docs/audio_visualization.md)
- [定位与六麦对GCC-PHAT时差诊断](docs/localization_srp_gcc.md)
- [事件录音](docs/event_recording.md)、[模型对接](docs/fault_pipeline.md)、[定时清理与容量保护](docs/storage_management.md)

声音事件、缓存、日志沿用原有存储管理：原始环形缓存120秒，普通10分钟、故障7天、待复核24小时/1GB、总量10GB/空闲5GB保护，每60秒检查。`review`和未登记旧录音不自动删除。

当前WPE+ILRMA的12秒片段获得了“串音更轻，目标保留”的试听反馈；完整材料保存在 `recordings/review/20261129_wpe_buffered/`。[方法对比与证据](docs/residual_improvement_20261129.md)。新增方向约束仍是试验，尚无稳定改善证据，通过同一录音入口的参数选择，不再单独提供Start文件；[方向试验的参数、完整音频及限制](docs/direction_guided_separation.md)。

固件基于ESP32-S3、ES7210和四麦阵列，36颗WS2812灯环用于指示方向。ODAS和旧算法的历史对照见 [ODAS接入记录](docs/odas_system.md) 和 [早期分离验证](docs/learned_separation_20261129.md)，不作为日常启动说明。

## 硬件与接线

当前固件按两组正交麦克风对配置，各对间距为 50 mm。

| 信号 | ESP32-S3 GPIO |
| --- | --- |
| ES7210 I2C SDA / SCL | 10 / 6 |
| I2S MCLK / BCLK / WS / DIN | 9 / 5 / 4 / 7 |
| 板级音频使能 | 13 |
| WS2812 数据 | 16 |
| KEY0（低电平按下） | 0 |

当前通道顺序为右、左、前、后。角度定义：0° 右、90° 前、180° 左、270° 后；实际使用时需核对麦克风位置与通道映射。

## 构建与烧录

已验证环境：ESP-IDF 5.5.4、目标 ESP32-S3。先进入 ESP-IDF 命令行环境，再执行：

```sh
git clone https://github.com/xkj000000/sound-sourcer.git
cd sound-sourcer
idf.py build
idf.py -p YOUR_SERIAL_PORT flash monitor
```

`sdkconfig.defaults` 保存板级配置，`dependencies.lock` 固定组件版本；首次构建由 IDF Component Manager 下载依赖。`build/`、生成的 `sdkconfig` 与 `managed_components/` 不纳入版本控制。

Windows 本机另有 `python tools/build_wrapper.py build` 包装脚本；其中的 ESP-IDF、Python 和工具目录按原开发机器设置，换机器时应调整路径，或直接使用标准 ESP-IDF 命令行。

包装脚本默认限制为两个并发编译进程，可用 `--jobs N` 调整，并自动处理缺失的 Windows 平台环境变量。本机 VS Code 已配置 `Ctrl+Shift+B` 调用该脚本编译整个固件；编辑器右上角“编译活动文件”不适用于此 ESP-IDF 工程。

## 录音

### 多声源自动检测（默认模式）

重新配置、构建并烧录固件后运行：

```sh
python -m pip install -r tools/requirements-audio.txt
python tools/record_sources.py --list
python tools/record_sources.py --port COM9
```

连接 USB_SLAVE，按 KEY0 同时开始/停止四麦录音。电脑端默认尝试同时跟踪最多 3 个声源；每次录音保存逐源增强事件WAV及 `events.jsonl`（声源编号、方向、录音时间、输入/输出 dBFS、活动状态、空间拟合分数与丢帧记录）。需要整场 `microphones.wav` 和 `source_001.wav` 等调试录音时，在 `storage_config.json` 开启 `save_full_raw` / `save_continuous_audio`。音量未校准为 dB SPL；声源编号表示空间轨迹，不代表说话人身份。

这是按当前 50 mm 正交阵列实现的多声源原型，需要实机验证分离和 USB 持续吞吐量；小阵列、相近方向、强混响与相关声源可能导致串音、漏检或虚假方向。程序不保证恢复所有声源。详见 [多声源使用与验证](docs/multi_source_recording.md)。

### 原有单声源模式

在 `idf.py menuconfig` → `AcousticEye` 中关闭 `ACOUSTICEYE_MULTI_SOURCE`，重新构建烧录，再使用下面的脚本。

USB_C / CH340 用于烧录和串口日志，USB_SLAVE / 原生 USB 用于录音数据。连接原生 USB 后，在 PC 上运行：

```sh
python -m pip install pyserial
python tools/record_wav.py --list
python tools/record_wav.py
```

也可用 `python tools/record_wav.py --port COM9` 指定端口。按 KEY0 开始录音，再按一次停止，文件默认写入本地 `recordings/`；录音时 LED35 显示蓝色。

## 测试与文档

```sh
python tools/test_localization.py
python tools/test_sources.py
```

定位数学参考测试验证时延符号、方向、直流偏置与频谱关系；多源/事件/模型测试需要NumPy。`python -m unittest discover -s tools -p test_odas.py -v` 会运行真实ODAS二进制，验证同步、停声、缺帧与业务接口；它们不能替代板端和房间串音验收。

- [定位检查与优化记录](docs/localization_review_20261113.md)
- [历史修改记录](alter_file.md)
- [V2 阵列设计方案](docs/mic_array_v2_design.md)（方案文档，当前定位固件仍使用上述 50 mm 正交阵列）

主要源码：`components/calc/` 定位算法，`components/audio_enhance/` 录音增强，`components/usb_stream/` USB 数据流，`main/` 应用与灯环控制。
