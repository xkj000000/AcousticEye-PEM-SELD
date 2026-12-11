# ODAS 完整引擎接入

2026-11-28：已下载、固定版本并编译上游 [introlab/odas](https://github.com/introlab/odas) 完整工程，接入 AcousticEye 的实时收包、事件录音和模型文件队列。没有把自编算法改名成 ODAS，也没有仅安装算法库后声称已接入完整系统。

## 使用

本文保留原ODAS定位/跟踪/DGSS接入记录，日常默认现为WPE+ILRMA分离、ODAS定位。根目录旧ODAS/USB启动文件已删除，日常只用 `start_wifi_recording.cmd`，换网络用 `configure_wifi.cmd`。BOOT控制开始/停止，同一块板子只能有一个接收器。

以下ODAS诊断命令需显式指定 `--engine odas`；命令行 `record_sources.py` 为兼容已有调用仍默认legacy。日常统一CMD明确指定 `--engine learned --wifi`，不会误用默认legacy。没有为诊断模式再保留单独Start文件。

流程：

```text
四麦同步采样 → ESP32 原始 PCM/采样序号 → Wi-Fi 无损传输
    → PC 恢复四通道 → ODAS 原生定位/跟踪/DGSS 分离
    → 各声源单独的增强 WAV、方位/活动状态
    → 原有事件切片与故障模型文件队列
    → 模型返回真实故障结果 → PC 回传 LED 掩码
```

ESP32 输入为 48 kHz、PCM16、四通道，顺序右/左/前/后；必须保留同步通道，不能先混成单声道。未压缩载荷约384 kB/s（3.072 Mbit/s），现有类型7差分传输为可逆压缩，电脑收到后逐样本恢复。BOOT 起止、认证、采样序号及断线停止规则沿用。

新版多源固件已移除录音中的板端单方向计算/方向包，主要负责采集、传输、按键和执行 LED 命令；`build/AcousticEye.bin` 已编译，未烧录。当前板上固件已传输同样的原始四麦数据，因此 PC 入口可直接使用；其中旧板端方向包只作诊断，不参与 ODAS 定位或增强。

## 实际使用的上游代码

固定提交：`004cb824c6073771cb23cf9139f01e9d8581025b`，记录在 `native/odas/upstream.lock.json`。源码在 `external/odas-upstream/`，原生运行文件在 `build_odas/bin/odaslive.exe`。

ODAS 执行 SRP-PHAT-HSDA 定位、Kalman 跟踪、DGSS 分离；不是直接把双麦 GCC 的单个峰当作多个声源。Python 只做本地 TCP 适配、声源编号、采样时钟、活动状态平滑和原有业务接口。

Windows 构建将 ALSA/PulseAudio 本机声卡输入禁用，使用 PCM 文件或 TCP；改动包含 Windows socket 类型、初始化及头文件兼容。`build_odas/port_audit.json` 审计了152份非输入输出 C 源码与上游完全一致，未改定位、跟踪、分离实现。

每场监测启动独立原生进程，三条127.0.0.1本机连接传送原始音频、轨迹和分离音频。输入与输出队列有上限；积压/进程失败明确停止，不静默丢帧。停止时发送 EOF 并排空输出，随后关闭此场引擎。不会暴露额外局域网监听端口。

端到端算法延迟用已知同步信号验证为1024采样（21.33ms），适配层按此对齐输出采样序号并裁去停止时的补零；它不包括 Wi-Fi、操作系统和写盘延迟。模型和事件 JSON 如实标记 ODAS 方法与延迟。轨迹编号不是人/设备身份。

## 参数与边界

`odas_config.json` 保存搜索仰角范围和活动判定参数。默认针对近水平方向，仰角0–8°，边界有小幅过渡；这样可避免共面四麦把上下镜像误当作两路。它不指定声源方位，也不需要固定声源标定，水平方向允许移动。**任意高度和三维定位未验证**；请尽量让测试声源与阵列接近同高，抬高/降低声源后的表现须另测。扩大仰角范围可能重新出现镜像竞争。

活动状态由 ODAS 概率进行0.1秒平滑，阈值0.5、分离输出下限−65 dBFS、释放0.2秒。原始概率和平滑概率均记录，避免把偶发概率尖峰持续显示成活动。预测方向标记 `predicted`，不会冒充新测量。轨迹内部可暂时保留，界面仅显示活动声源。

默认保存 DGSS 的 `separated` 输出。上游多源后滤可用 `--odas-output postfiltered` 试验，但已知信号测试发现它可能严重削弱目标，因此没有默认启用。当前固定上游实际可用 DDS、DGSS；配置中出现的 DMVDR 未实现，入口不会提供不可用模式。

输出继续保存至 `recordings/managed/日期时间/`：`sound_events/` 为各路单声道事件 WAV 和 JSON，`handoff/audio/` 与 `handoff/requests/` 为模型输入，`.odas/` 保存配置、日志和运行统计。模型默认48 kHz、2秒窗口/1秒步长，参数仍在 `fault_pipeline_config.json`；真实故障模型还需第二阶段提供。存储清理和原始60秒环形缓存沿用 `storage_config.json`。

## 验证

已用用户明确为全程双源、位置固定的46.469秒材料离线通过完整入口，产生两路轨迹、独立事件录音及模型窗口；单独原生文件处理约1.3秒。两路方向分布与此前程序不同，缺少物理角度真值，不能宣称新角度准确，也不能仅凭两个文件就判定分离达标。

该材料弱一路约在启动1.3秒后形成轨迹；1024采样只是分析合成延迟，不包含初始声源发现时间。新轨迹形成前没有对应的完整分离历史，事件预录不能凭空恢复这部分；原始环形缓存仍保留输入供复核。

真实播放速度的10秒本机TCP回放也已通过：原生进程正常退出、输入队列峰值12/512、输出队列峰值24/2048、两路事件文件、16个模型请求，停止后存储登记全部解除活动占用。未生成整场原始/连续大WAV。报告在 `.migration/odas_paced_validation/report.json`；此检查不连接板子，不能当作Wi-Fi实机吞吐量测试。最后完整测试集113项，其中107项通过、6项可选ssspy检查跳过；固件构建退出码0。

`tools/test_odas.py` 启动真实 ODAS 可执行文件，验证已知同步参考的输出对齐、一路停声另一路继续、真实引擎退出、静音无虚假事件、缺帧时间标记和模型/事件文件。合成信号测试不是房间中音乐串音的质量证明。接下来仍需用两首不同音乐重新实录，对比目标失真、另一方向残留、移动时换轨及弱一路是否漏检。

离线复现：

```powershell
python tools/record_sources.py --engine odas --max-sources 2 --fault-pipeline --input 四麦录音.wav --dir .migration/odas_check
python -m unittest discover -s tools -p test_odas.py -v
```

## 重建与许可证

本机已构建可直接运行。重新安装时使用支持 zstd tar 的 Python 3.14，运行 `python tools/install_odas_toolchain.py`；该脚本从 MSYS2 官方源下载固定的23个UCRT依赖包，逐包核对 `native/odas/toolchain.lock.json` 中的SHA256，仅解压项目目录。之后运行 `tools/maintenance/build_odas.cmd`；缺少上游源码时会下载固定提交。构建使用本机 `D:/vs/` 中的 CMake/Ninja，换电脑需调整脚本对应工具路径。未安装系统服务、WSL、声卡驱动或全局工具链。

ODAS 源码为MIT，许可证随完整源码保留。依赖不全是MIT：FFTW为GPL，libconfig为LGPL，GCC运行库等分别按各自许可证；版本/包来源见锁文件，MSYS2依赖随包保留在 `external/odas-toolchain/ucrt64/share/licenses/` 等目录。分发二进制时需同时遵守相关依赖的许可证，不能只按ODAS的MIT处理。
