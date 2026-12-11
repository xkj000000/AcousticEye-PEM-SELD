# 维护与离线工具

此目录不用于日常联网录音。项目根目录只保留录音、配网、声谱三个入口。

- `build_odas.cmd`：安装/重建ODAS本机程序。已有`build_odas/bin/odaslive.exe`时日常不需要运行。
- `separate_saved_audio.cmd`：将保存的48kHz/PCM16四通道WAV拖入，进行原有固定位置ILRMA离线实验；输出仍为项目根目录的`recordings/review/`，不连接板子。它不是日常WPE缓冲处理流程。

两个脚本都会先回到项目根目录再运行，移动位置不会改变数据保存目录。

方向约束试验不再提供额外Start文件。在项目根目录打开CMD，使用统一入口并指定配置即可：

```bat
start_wifi_recording.cmd --learned-config learned_stream_srp_guided_config.json
```

双击联合监测入口时，默认使用方向分离。示例显式启用对应的 WPE+ILRMA 实验配置。试验方法与验证限制见[方向引导说明](../../docs/direction_guided_separation.md)。
