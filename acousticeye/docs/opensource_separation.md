# 开源空间分离后端与测试

2026-11-29最新：默认入口已使用ssspy ILRMA并新增NARA-WPE；完整作者FastMNMF2仓库与MIT参考实现也已下载并实际比较，但没有替换已获试听认可的WPE+ILRMA路线。[本轮串音检查与实际结果](residual_improvement_20261129.md)。下方ODAS与旧ssspy记录属于此前阶段。

2026-11-28后续：已完成完整ODAS工程的Windows原生编译及实时接口接入，日常Wi-Fi入口改用ODAS，详见[完整ODAS系统](odas_system.md)。以下ssspy内容为此前候选的记录，不是当前日常入口。

2026-11-27 核对 GitHub 源码后，已加入可选的 ssspy 离线后端；日常录音仍使用原增强方法。此次分析没有连接 ESP32、启停接收器或烧录固件。BOOT 起止、Wi-Fi 无损四麦传输及模型文件队列维持原流程。

2026-11-28更新：日常几何空间波束保留，但其维纳后滤已默认关闭，以修正最新弱双源录音中的误削。此修改不代表切换到ssspy；新录音检查见 `docs/directional_validation.md`。

## 项目选择

| 项目 | 能力与许可证 | 本机处理 |
| --- | --- | --- |
| [ODAS](https://github.com/introlab/odas) | C 实现定位、跟踪、分离和后滤波，MIT | 已下载固定提交、完成Windows文件/TCP接口构建并接入日常Wi-Fi入口；保留原生定位/跟踪/分离核心，详见新系统说明 |
| [ssspy](https://github.com/tky823/ssspy) | Python 多通道分离算法工具箱，Apache-2.0；有 Windows 测试配置 | 已安装固定版本 0.2.0，接入 cACGMM 空间聚类；方向由 GCC-PHAT 提供，之后用学习到的空间统计进行 RTF-MVDR 波束形成 |
| [pyroomacoustics](https://github.com/LCAV/pyroomacoustics) | 房间模拟、波束形成、定位和分离参考实现，MIT | 保留为其他算法和房间模拟的参考；不是即插即用的现有设备驱动 |

安装发布版库不是实际分离达标的证明。本轮 ssspy 默认 FastMNMF 设置在合成对照中分离不足、耗时较高，没有启用它。最终仍需验证两路目标保真、相互抑制、移动时表现及真实故障声的模型效果。

## 接口与环境

`tools/ssspy_backend.py` 提供 `separate_block(samples, angles, config)`，输入为 48 kHz 四麦浮点 PCM 和当前 GCC 方向，输出为同样采样长度的逐源音频及统计。它不连接硬件，不生成声源身份，也不运行故障检测。

上游 cACGMM 的 EM 更新直接调用 ssspy 0.2.0；适配层通过初始化回调引入方向信息，随后以估计的目标/干扰协方差计算 RTF-MVDR。无固定位置标定、无预训练人声模型、无 AGC。依赖的许可证随已安装包保留，依赖版本在 `tools/requirements-separation.txt`。

已创建独立 `.venv-separation`（Python 3.12）；没有改动日常录音使用的 Python 环境。需要重建时可用本机 uv：

```powershell
uv venv --python 3.12 .venv-separation
uv pip install --python .venv-separation/Scripts/python.exe -r tools/requirements-separation.txt
```

分离使用 2048 点 FFT、512 点步长、8 次 EM。比较工具按 2 秒主体加前后各 0.125 秒上下文处理，相邻块交叉渐变。它是缓冲块处理接口，**尚未接入实时收包线程**；不能直接放进每 256 点的回调中，否则会阻塞接收。进入实时流程仍需独立工作队列、缓冲延迟标记和积压检查。

## 两种策略与已知边界

- `guarded` 为适配层默认值：比较多空间分布与单空间分布的统计拟合证据；证据不足的频点回退至几何分离，以免把不易区分的平稳声音误削。该检验在主要声源子空间内进行，以减少对低能量数值残差的过拟合。此保护是本项目适配逻辑，不是 ssspy 上游提供的达标保证。
- `learned` 为显式实验选项：使用当前音频块学习到的 RTF。对有调制的双源合成例表现较好，但在某些同频谱平稳双源及移动例中曾出现串音或目标误削，不能作为任意故障声音的默认处理。

本轮真实双音乐录音的 `guarded` 策略只在少量频点采用学习 RTF，因而它通过的保护测试不能用于证明 `learned` 的实际音质。两种策略必须分别验收，不能将一种策略的测试结果套到另一种。

## 实物录音比较

用户录音 `recordings/managed/20261126_221922_494372`：44.4747 秒、BOOT 停止、记录缺帧 0。比较选取原始时间 28–36 秒、源编号 1/5 的完整区间；两路 GCC 方向逐块取圆周中位数，没有手填固定方位。原版取实际保存的事件 WAV。

```powershell
.venv-separation/Scripts/python.exe tools/compare_separation_backend.py --session recordings/managed/20261126_221922_494372 --start 28 --seconds 8 --sources 1 5 --rtf-policy learned --output .migration/directional_comparison/github_music
```

结果在 `.migration/directional_comparison/github_music/`：

- `source_001_ab.wav`、`source_005_ab.wav`：原版 8 秒、停顿 0.3 秒、开源学习后端 8 秒；仅预览匹配 RMS。
- `source_*_ssspy.wav`：未匹配音量的候选；`source_*_original.wav`：同一时段原版。
- `report.json`：各块方向、处理时长、策略、权重和削波情况。8 秒音频约处理 7.2 秒（本机低优先级、单 BLAS 线程）；候选没有满幅削波。该结果不是实时无线吞吐验收，缓冲也会增加延迟。

原始输出的 400–4000 Hz 幅值平方相干度均值约 0.364，未保护学习版约 0.019。这只是输出依赖代理，不是可信的串音抑制 dB；误削目标同样可能降低相干度。尚缺独立音乐参考及用户试听结论，不能称为已达标。

### 2026-11-27 新录音

用户新完成的 `recordings/managed/20261127_172739_918652` 为 37.1787 秒、BOOT 停止、日志缺帧 0，四麦原始数据无满幅削波。接收进程为 `python -u tools/record_sources.py`，实际使用 USB、最多3路；不要误称该轮验证了 Wi-Fi。两条主轨迹 1/2 从开始连续保存到结束，另有 3/4 号约2秒的短暂额外候选。仅凭编号不判断额外候选一定是真实声源或假峰。

本轮使用同一上游版本和参数，先比较中段 16–24 秒，再处理整个37.1787秒；方向均来自本轮 GCC 日志。没有修改接收进程、连接板子或切换默认增强。

- 中段比较：`.migration/directional_comparison/20261127_172739_918652/source_001_ab.wav`、`source_002_ab.wav`，前8秒原版、静音0.3秒、后8秒候选，匹配预览音量。
- 完整逐源候选：该目录 `full/source_001_ssspy.wav`、`full/source_002_ssspy.wav`，各37.1787秒，未额外匹配音量。
- 两组 `report.json` 记录处理策略、来源、分块方向和统计。完整处理约32.03秒；导出的6个完整WAV（含原版及长AB）格式/采样长度检查通过，候选和预览均未发现满幅削波。

全段400–4000 Hz 输出间幅值平方相干度均值为原版0.2587、学习候选0.02315；中段为0.2720/0.01534。这是依赖程度代理，不构成真实串音抑制量或目标保真验收。新录音的用户试听结论仍待补充；默认增强保持 geometric。

## 跟踪修正

原跟踪只按方向候选的 `last_seen` 删除轨迹，忽略输出仍有独立声音证据，导致固定双音乐场景不断换号。现在近期强独立声音证据可将几何漏检容忍从 2 秒有界延长至 4 秒；无证据时仍按原超时退出。增加无歧义情况下的较宽角度匹配，允许弱源初始偏差或移动纠正。

超过 0.2 秒没有新方向测量时，JSON 写入 `direction_status: held`、`direction_age_s`，终端标记“方向待更新”。保留的轨迹不代表新的精确角度，声音活动显示仍由独立证据决定，停声后不能继续显示活动。

同一 44.47 秒真实数据离线重放后，轨迹编号数从 5 减到 2；第二方向最长约 3.85 秒沿用旧估计，**仍有定位缺口**。不能将编号稳定当成定位或分离质量已达标。报告在 `.migration/directional_comparison/ssspy_music/tracking_replay.json`。

## 检查

```powershell
python -m unittest discover -s tools -p "test_*.py"
.venv-separation/Scripts/python.exe -m unittest discover -s tools -p "test_ssspy_backend.py"
```

自动检查涵盖原有传输/事件/协议、持续声音时方向漏检、缺口保留上限、静音退出、初始角度纠正，以及可选后端的采样时钟、源顺序、目标增益、移动合成例、调制混响合成例。合成结果不能替代真实房间、快速移动或故障模型验收。
