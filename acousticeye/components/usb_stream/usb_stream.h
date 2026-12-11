#ifndef __USB_STREAM_H
#define __USB_STREAM_H

/**
 * @file usb_stream.h
 * @brief 增强音频 USB 数据流接口。
 *
 * 本模块把增强后的 PCM 音频按自定义帧协议通过 ESP32-S3 原生
 * USB-Serial/JTAG 接口（Micro-B 口，GPIO19/20）发送到 PC。
 * 独立的后台发送任务保证即使 PC 端未及时读取，音频采样任务
 * 也不会被阻塞，来不及发送的帧直接丢弃并计数，避免音频撕裂。
 */

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

/**
 * @brief 初始化 USB 数据流模块。
 *
 * 安装 USB-Serial/JTAG 驱动并创建后台发送任务。
 * 必须在 usb_stream_send_* 系列接口之前调用一次。
 */
void usb_stream_init(void);

typedef enum {
    USB_COMMAND_PING,
    USB_COMMAND_RECORD,
    USB_COMMAND_LED_MASK,
    USB_COMMAND_WIFI_CONFIG,
    USB_COMMAND_KEEPALIVE,
} usb_command_kind_t;

typedef struct {
    usb_command_kind_t kind;
    uint32_t sequence;
    bool recording;
    uint64_t led_mask;
    uint32_t ttl_ms;
    bool from_wifi;
    char ssid[33];
    char password[64];
    char token[65];
} usb_stream_command_t;

/** Non-blocking AE1 command receiver. CRC-16/XMODEM protects every command. */
bool usb_stream_poll_command(usb_stream_command_t *command);

/**
 * @brief 发送一帧增强后的 PCM 音频数据。
 *
 * @param pcm 16 bit 单声道 PCM 采样，小端字节序。
 * @param n   采样点数量，单帧最多 256 点。
 *
 * @note 发送队列满（PC 端读取不及时）时本帧会被丢弃，
 *       丢帧数可通过 usb_stream_stats() 查询。
 */
void usb_stream_send_pcm(const int16_t *pcm, int n);

/** Four interleaved int16 channels, preceded by a uint64 sample index.
 * Index advances even when packets are dropped; resets at recording start. */
void usb_stream_send_raw(const float mic[4][256], uint64_t sample_index);
void usb_stream_send_direction(uint64_t sample_index, float angle, const float levels[4],
                               float delay_x, float delay_y);

/**
 * @brief 发送“开始录音”事件帧，PC 端据此新建一个 WAV 文件。
 */
void usb_stream_send_start(void);

/**
 * @brief 发送“结束录音”事件帧，PC 端据此收尾保存 WAV 文件。
 */
void usb_stream_send_end(void);

/**
 * @brief 发送一行文本日志帧，PC 端脚本会打印该内容。
 *
 * @param fmt printf 风格格式串。
 * @param ... 可变参数。
 */
void usb_stream_send_log(const char *fmt, ...);

/**
 * @brief 读取发送统计信息。
 *
 * @param rec_out       输出成功入队的帧数。
 * @param drop_out      输出因队列满被丢弃的帧数。
 * @param tx_fail_out   输出写入 USB 超时或不足的帧数。
 * @param connected_out 输出 USB-Serial/JTAG 是否已连接到主机。
 */
void usb_stream_stats(uint32_t *rec_out, uint32_t *drop_out,
                      uint32_t *tx_fail_out, bool *connected_out);
/** @brief 实际发送缓冲帧数，PSRAM可用时1024，内部RAM回退为24。 */
unsigned usb_stream_buffer_frames(void);

#ifdef __cplusplus
}
#endif

#endif /* __USB_STREAM_H */
/***************************************************************END OF FILE****/
