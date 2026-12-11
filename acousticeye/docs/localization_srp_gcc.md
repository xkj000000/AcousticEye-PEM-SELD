# SRP-PHAT主定位与GCC-PHAT时差诊断

后续已新增[方向约束分离试验](direction_guided_separation.md)：独立入口能让可信SRP方向进入实际音频滤波；默认入口仍沿用本文的方向关联模式。以下“未直接输入ILRMA”描述基础学习器，试验分支是在学习后调整实际推理滤波器，不改ILRMA训练核心。

2026-11-29。默认启动仍是 `D:\AcousticEye\start_wifi_recording.cmd`；正常退出旧接收器并重新打开后生效，BOOT控制整场启停。板子继续传同步原始四麦，WPE+ILRMA继续分离声音。此次没有连接硬件、启停用户录音进程或烧录。

## 算法的分工

原生ODAS已经实现SRP-PHAT-HSDA方向搜索与Kalman跟踪，本次沿用该成熟核心。SRP-PHAT把多个麦克风对的PHAT相关信息联合起来，在候选空间方向上评分；无需另外把定位改回“两对麦克风各取一个峰”。

本次补齐的是**主方向输出、采样时刻关联和可检查的六对时差记录**。ILRMA学习到的传递关系只用于将分离分量与SRP轨迹关联，以及在匹配失败时保留明确标注的估计；不会把ILRMA方向估计冒充本帧原生SRP测量，也没有把定位角度直接输入ILRMA。

数据流：

```text
同步原始四麦
 ├─ ODAS的GCC-PHAT相关 / SRP-PHAT-HSDA方向搜索 / Kalman跟踪
 │     └─ 按采集样本时钟保存轨迹历史
 └─ WPE → ILRMA → 两路增强声音
          ├─ 在对应采集时刻查找SRP轨迹，与分量作一对一关联
          ├─ 写声音事件和模型任务
          └─ 后台低频计算六麦对GCC-PHAT诊断
```

四个真实麦克风是右、左、前、后，共六对；36颗LED不等于36麦。当前几何按两对对边50mm配置，实际物理位置仍需实测核对。配置几何下，对边最大时差约7个48kHz采样、145.8微秒；相邻麦对约4.95采样。诊断峰必须位于对应的物理范围内。

## 历史方向与当前方向

缓冲增强音频可能落后原始输入几十秒。`tools/localization_evidence.py::TrackHistory`保留至少120秒ODAS轨迹，`LearnedEngine._drain()`按增强帧的**原始采样序号**查表，不拿电脑当前时刻的方向贴到几十秒前的声音上。

- 分量和轨迹必须一对一关联，方向差不超过30°，且学习到的空间方向评分不低于0.3。
- 若两种最大匹配数方案的总角度误差相差不超过5°，不任意选定有歧义的分量归属，相关方向标为未确认。
- 两分量方向相距不足30°时，不把一个峰硬拆为两份可信方向。
- 原生跟踪可短时预测：必须仍满足原有活动/平滑概率条件，且最近一次有效证据距该采集时刻不超过0.2秒。预测仍标为 `predicted`，不伪装成新测量。
- 没有对应采集帧、轨迹失活、缺帧或预测过期时，`direction_valid:false`；保留的学习窗口估计标为 `unconfirmed_interval_estimate`，终端显示“方向未确认”。
- 原始轨迹存在分析与平滑延迟；采样对齐表示遵循ODAS适配器的采集时钟，不代表得到无延迟的真实瞬时角度。

逐帧记录新增/使用 `direction_sample`、`direction_age_s`（轨迹状态时刻到该输出采样时刻）、`direction_measurement_age_s`（距离最近有效证据）、`native_source_id`、`native_track_id`、`learned_direction_deg` 与关联误差。

LED仍需要**现在**有活动且新鲜的方向证据。除0.75秒墙钟时效外，也检查轨迹相对于当前采样时钟的积压，避免刚刚收到的旧轨迹误算成新鲜方向。旧场BOOT停止后控制权限仍撤销。

## 六对GCC-PHAT诊断

`gcc_diagnostic()`对实际原始四麦4096采样窗（约85ms）计算，频带150–4000Hz、8倍时差插值，每秒保存一组；计算放在已有分离后台，不在收包线程执行FFT。

符号约定：**第一支麦到达时间 − 第二支麦到达时间**。正值表示声音更晚到达第一支麦。一个采样等于约20.83微秒。

每对包含：

- `measured_peak_tdoa_samples`：这段混合录音的最强候选峰；`candidates`最多列三个正相关局部峰，含采样数、微秒和相关值。
- `maximum_physical_delay_samples`：根据两麦间距得到的可行范围。
- `predictions_from_srp`：由该窗末尾的SRP方位及配置几何推算的时差，另列相关响应用于比较。

**混合音频的候选峰不直接属于某个声源。SRP推算的时差也不冒充GCC独立测量。** 两源同时说话或存在反射时，每对峰可能混杂，不能简单挑两个峰就宣称测出了两源的真实时差。数字静音没有峰，缺帧窗明确记为无效。

GCC诊断随后台分离推进而生成，可能晚于实时SRP轨迹日志；它的 `start_sample/end_sample` 始终指向实际采集区间，不用文件修改时间代替声音发生时间。

## 存放和调用

令 `S=recordings\managed\<本次场次>`。

| 位置 | 写入方/内容 | 读取方 |
| --- | --- | --- |
| `S\.localization\config.json` | `LocalizationEvidence`：主定位、几何、日志频率、时差符号、关联限制 | 排查与复现 |
| `S\.localization\srp_tracks*.jsonl` | `LearnedEngine._locate()`：约5Hz保存原生轨迹、活动概率、预测状态和证据年龄 | 人工检查定位；逐帧关联实际使用内存历史 |
| `S\.localization\gcc_phat*.jsonl` | 分离后台：约1Hz保存六对测得的候选时差及SRP预测时差 | 时差/几何诊断；不作为第二阶段故障分类输入 |
| `S\events*.jsonl` | 每个增强帧的主方向、来源、可信状态和原生ID | 逐帧核对和离线分析 |
| `S\sound_events\*.json` | 该分段有效方向的圆周平均、`direction_valid_fraction`、涉及的定位方法和原生ID | 声音事件复查；不再所有分段沿用事件最初角度 |
| `S\handoff\requests\*.json` | 2秒模型窗口的方向有效性、有效占比、定位方法列表和原生ID | 第二阶段扫描入口；WAV仍为增强音频 |
| `S\processing_manifest.json` | 本场文件路径索引，含主定位与时差日志 | 从场次查找对应输出 |

日志采用8MB/3份备份轮转，并登记到既有存储管理器。内存轨迹历史有时长上限。`learned_stream_config.json`显式启用 `use_odas_localization:true` 和 `gcc_diagnostics_enabled:true`；后者可关闭额外GCC诊断，不会关闭ODAS内部GCC/SRP定位。

## 验证范围

自动化验证包含已知3.25采样延迟的符号与幅值、已知平面波六麦对预测一致性、静音无假峰、物理时差边界、旧/未来轨迹不得借用、两分量不能匹配同一轨迹、短期预测过期和有界历史；事件JSON也验证了未确认方向不进入有效角度平均。

现有51.968秒实录在 `.migration/srp_gcc_validation/` 与 `.migration/srp_gcc_confirmed_replay/` 完整回放，按真实速度的接收/存储测试在 `.migration/localization_paced_validation/`。新版定位记录不改变已认可的WPE+ILRMA声音处理；应以两路WAV逐字节比较验证。

仍可能出现弱源定位漏检与轨迹重新编号。未知方向会明确标注，不靠长期保留旧角度掩盖。没有实测方位真值，不能把输出小数角度或1°扫描当成1°精度；此次也没有验证真实Wi-Fi新录音、快速移动定位或外部故障模型。
