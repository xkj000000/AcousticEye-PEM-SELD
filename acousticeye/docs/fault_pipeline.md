# 定向增强与故障检测对接

2026-11-29：新缓冲ILRMA入口使用 `learned_fault_pipeline_config.json`，发布队列128/待返回256，沿用本文件的交接协议。流程与每一步实际存放路径见[信号处理说明](signal_processing_pipeline.md)。`capture_sample_rate=48000`表示采样序号基准；模型WAV自己的采样率在`sample_rate`，两者应分别解释。

当前流程负责四麦同步采集、ODAS SRP-PHAT定位、WPE+ILRMA增强分离、保存原始与增强WAV、切片交付、接收模型结果和控制故障方向LED。**仓库内没有第二阶段故障检测模型，不会根据音量伪造故障结论。** 下文固定方向/GCC波束命令属于早期USB算法的诊断参考，日常统一使用Wi-Fi入口和`learned_fault_pipeline_config.json`。

## 本机启动

通过Wi-Fi接收时，先双击 `configure_wifi.cmd` 完成USB配网，以后使用 `start_wifi_recording.cmd`。同一套增强、WAV切片、模型返回与BOOT控制逻辑继续生效；见 [Wi-Fi配置说明](wifi_setup.md)。

根目录旧USB故障流程启动脚本已删除。双击 `start_wifi_recording.cmd` 后等待连接成功，**按一次BOOT开始采集、增强和模型切片，再按一次BOOT停止并保存**。安静时不会停止整场监测，也不会自动开始；Ctrl+C等待保存并退出。

### 旧版USB诊断命令（非日常入口）

```powershell
python tools/record_sources.py --fault-pipeline --max-sources 2 --pipeline-config fault_pipeline_config.json
```

默认是全周自动测角。若设备位置固定，先单独运行各设备完成方向标定，再显式给出方向，能够保持设备编号和持续音频通道：

```powershell
python tools/record_sources.py --fault-pipeline --directions 80 150
```

固定方向作为 GCC-PHAT 局部测角的先验：有足够声音时仍对各路六对麦克风的残余互谱执行 PHAT 归一化和时延评分，再用测得的方向更新波束。安静时维持通道，活动标签退出，模型仍按窗口切片。自动模式只给已检测到的方向分路，不能保证检出任意微弱、相近或高度相关的声源；未检出的声音仍在最近60秒原始缓存内。

## 默认参数

另有[自动事件录音](event_recording.md)，参数位于 `event_recording_config.json`。它将每个声源的声音按预录和安静时间保存至 `sound_events/`，不改变以下模型窗口。

修改根目录 `fault_pipeline_config.json`，重启接收器生效：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `model_sample_rate` | 48000 | 单声道 PCM16 模型输入；还支持 24000/16000/12000/8000 |
| `window_seconds` | 2.0 | 每个模型 WAV 的时长，最长60秒 |
| `hop_seconds` | 1.0 | 新切片间隔，不能大于窗口 |
| `result_timeout_seconds` | 30.0 | 结果有效期，从完成片段发布时开始 |
| `alarm_hold_seconds` | 5.0 | 单次故障告警保持时长；后续故障刷新，较新的正常结果解除 |
| `max_pending` | 64 | 等待模型的片段上限 |
| `publish_queue_size` | 8 | 后台写盘队列上限 |
| `max_direction_spread_deg` | 20.0 | 超过此方向散布不点灯，仍交付音频 |

模型时长和步长必须能对应整数个采样点。降采样在后台对副本做低通滤波再抽取，不改变48 kHz原始录音。`allow_test_results` 默认关闭；只有独立联调时才可以在配置加入 `"allow_test_results": true`，允许带 `test_result:true` 的手动测试结果点灯。

首次模型判断至少需要积累一个完整窗口，再加上模型计算时间；后续按步长持续交付。停止时不足一个窗口的尾部可由事件WAV和最近原始缓存复核，不会补零伪装成完整模型输入。实时入口默认使用[存储管理](storage_management.md)：关闭整场大WAV，按分类定时清理和控制容量；调试模式的连续标准WAV仍受约4 GiB格式限制。

## 处理路径

1. ES7210 以48 kHz、16位同步采集四麦，通道顺序为右、左、前、后。
2. 电脑先用联合空间协方差拟合区分重叠的候选方向，再为每个候选扣除其他方向估计成分，对六对残余互谱做 GCC-PHAT 测角。不能仅用单组相关主峰宣称分离出多个声源。
3. 每路按照 GCC-PHAT 估计方向计算四麦时延，联合空间波束保留目标方向并压低其他已知方向，随后重叠相加。维纳后滤默认关闭（`directional_config.json` 的 `wiener_enabled:false`），避免误削目标；元数据记录实际启用的增强方法。
4. 每个声源都保存增强 WAV，按窗口/步长生成已完成的模型片段。声音活动判定仅影响显示和元数据，不作为切片删除条件。频带、降噪参数仍需用实际故障数据验证，避免抹掉故障特征。
5. 采集与文件/结果处理分线程。队列或模型积压时记录跳过窗口，事件录音与原始短时缓存仍工作；超时不等于正常。磁盘错误会明确报错并停止，而不是悄悄漏写。

## 交付目录

```text
recordings/managed/本次会话/
  raw_context/                故障原始证据及停止时的最近缓存
  events.jsonl                每帧方向、活动、GCC-PHAT方法、时延、丢帧等
  handoff/
    session.json              协议、会话标识、处理参数
    audio/<segment_id>.wav    模型输入片段
    requests/<segment_id>.json  模型可领取的任务
    results/<segment_id>.json   模型写回的位置
    processed/                已处理结果
    processed_requests/       已完成的任务
    rejected/                 格式错误、身份不匹配、重复等结果
    expired/                  超时未返回的任务
    status.json               待检测数量、告警、背压计数、板子回执
    pipeline_events.jsonl     任务发布、结果、超时等审计记录
```

WAV 先写临时文件，关闭并改为正式文件名，最后原子发布请求 JSON。**模型应只扫描 `requests/*.json`，不要扫描临时音频或连续录音文件。** 对每个 `segment_id` 去重处理。生产环境只允许一个模型消费者；多消费者时需自行加原子领取机制。结果被接收后，请求移到 `processed_requests`；超时请求移到 `expired`，但历史音频仍保留。当前程序不自动清理历史录音和片段，需要按磁盘容量归档。

## 发给第二阶段的任务

请求 JSON 主要字段如下，`audio_path` 相对于本次 `handoff/`：

```json
{
  "protocol": "acousticeye.file.v1",
  "session_id": "本次唯一会话标识",
  "source_id": 1,
  "segment_id": "本次唯一片段标识",
  "audio_path": "audio/本次唯一片段标识.wav",
  "sample_rate": 48000,
  "channels": 1,
  "sample_width_bytes": 2,
  "start_sample": 0,
  "end_sample": 96000,
  "direction_deg": 83.42,
  "direction_valid": true,
  "missing_samples": 0,
  "model_input": "enhanced_source",
  "localization_method": "multi_pair_gcc_phat",
  "enhancement_method": "regularized_spatial_beamformer",
  "enhancement_version": 2
}
```

时间是设备采样时钟：`start_sample/end_sample` 是48 kHz原始采样索引，即使模型输入降至16 kHz也保持原坐标；`time_start_s/time_end_s` 对应录音相对秒数。`created_at` 是电脑生成任务的UTC时间，不是声音开始时刻。另有方向散布、活动比例、音量、削顶比例。方向分数和活动标签不是故障概率。

空压机单设备参考麦模式中，`model_input` 为 `raw_reference_mic_1`（右麦），`enhancement_method` 为 `none`。方向和活动仍来自同一时刻的声源轨迹。其他增强模式和旧请求按 `enhanced_source` 处理。

## 第二阶段如何返回

真实模型处理 WAV 后，将结果先写 `.tmp`，完成后原子改名到 `handoff/results/<segment_id>.json`：

```json
{
  "protocol": "acousticeye.result.v1",
  "session_id": "原任务session_id",
  "source_id": 1,
  "segment_id": "原任务segment_id",
  "is_fault": true,
  "label": "bearing_fault",
  "score": 0.91,
  "model_name": "实际模型名称与版本"
}
```

`is_fault` 必须是JSON布尔值。阈值和类别由第二阶段决定，`score` 可为任意有限异常分数，不强行解释为概率。正常结果也必须显式返回 `is_fault:false`，不能用不返回结果表示正常。

Python 模型可以将 `tools/` 加入导入路径，直接使用已提供的结果写入适配器：

```python
from submit_model_result import submit_result

# decision、label、score 必须来自你们自己的真实模型。
submit_result(request_path, is_fault=decision, label=label,
              score=score, model_name="your-model-v1")
```

模型部署在另一台电脑时，可共享本次 `handoff/` 目录；当前实现是文件协议，没有开放HTTP服务，也不会自动上传录音。

## 点灯规则

主机只使用本地任务中已验证的方向，忽略结果里额外附带的方向。结果身份、顺序、时效、丢帧、方向散布和当前轨迹都要符合要求，才允许点灯。旧正常结果不能清除新故障，多声源故障可以同时点亮多个灯位。历史或方向不明的故障结果仍记录，但不指向当前设备。

36颗LED每颗覆盖10°，灯位下标 `floor(angle/10)`，角度统一到 `[0,360)`。故障灯红色，录音状态灯蓝色；最后一颗同时承载两种状态时，红色故障优先。普通声源方向在故障模式下不会被画成红色告警。

电脑每秒刷新故障灯位掩码，板子超过5秒未收到刷新就清除告警，避免断线后旧指示一直保留。CRC错误的命令被忽略；`AE1 ACK` 是固件接收确认，可在 `status.json` 核对，不能仅凭电脑发出指令就认定板子收到。ACK表示指令已应用到灯控状态，并不等于人工确认LED硬件亮灯。

## 接口与硬件测试

```powershell
python tools/test_sources.py
python tools/test_fault_pipeline.py
python tools/test_localization.py
```

`submit_model_result.py` 的命令行只生成带标记的手动联调结果，不检测故障，生产默认拒绝：

```powershell
python tools/submit_model_result.py --request 实际requests任务路径.json --decision fault --label integration_test --score 1 --manual-test
```

固件更新使用 `python tools/build_wrapper.py -p COM5 flash`；端口按实际设备选择。运行旧固件时，主机5秒内没有AE1确认将报错，避免表面运行却不能控制LED。
