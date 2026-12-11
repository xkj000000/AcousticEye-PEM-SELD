#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#include "driver/usb_serial_jtag.h"
#include "esp_log.h"
#include "esp_heap_caps.h"

#include "usb_stream.h"
#include "wifi_stream.h"

/**
 * @file usb_stream.c
 * @brief 增强音频 USB 数据流实现。
 *
 * 帧协议（全部小端）：
 *   偏移 0~1  同步头  0xA5 0x5A
 *   偏移 2~3  序号    uint16，每发一帧自增，PC 端据此统计丢帧
 *   偏移 4    类型    1=PCM 2=开始录音 3=结束录音 4=日志文本 5=四麦原始音频
 *   偏移 5~6  负载长度 uint16，PCM 为采样点数 x2，日志为字节数
 *   偏移 7~   负载
 *
 * 数据通过 USB-Serial/JTAG 发送。发送由独立任务完成：音频采样任务
 * 只负责往队列塞帧，队列满（PC 没在读）时丢弃新帧并计数，保证采样
 * 节奏不被 USB 阻塞打乱。
 */

static const char *TAG = "usb_stream";

/** @brief Raw payload: sample index + 256 x four int16 samples + Adler-32. */
#define US_PAYLOAD_MAX      (8 + 4 * 256 * 2 + 4)
/** @brief 帧头固定长度（同步头 2 + 序号 2 + 类型 1 + 长度 2）。 */
#define US_HDR_SIZE         7
/** @brief 单个发送缓冲区大小。 */
#define US_BUF_SIZE         (US_HDR_SIZE + US_PAYLOAD_MAX)
/** @brief 发送缓冲池数量。 */
#define US_QUEUE_LEN        24
#define US_PSRAM_QUEUE_LEN  1024
/** @brief 为开始/停止和命令确认保留缓冲，音频拥塞时仍能切换状态。 */
#define US_CONTROL_RESERVE  4
/** @brief 合并短音频帧，避免每5ms一次小TCP写入引起吞吐抖动。 */
#define US_WIFI_BATCH_FRAMES 4
/** @brief 一次 USB 写入等待超时，超时后放弃本帧防止任务卡死。 */
#define US_TX_TIMEOUT_MS    100

/** @brief 帧类型定义。 */
enum {
    US_TYPE_PCM   = 1, /**< PCM 音频帧。 */
    US_TYPE_START = 2, /**< 开始录音事件帧。 */
    US_TYPE_END   = 3, /**< 结束录音事件帧。 */
    US_TYPE_LOG   = 4, /**< 文本日志帧。 */
    US_TYPE_RAW   = 5, /**< uint64 sample index + 256 x 4 int16 PCM. */
    US_TYPE_DIRECTION = 6,
    US_TYPE_RAW_DELTA = 7, /**< Lossless second-order PCM delta coding. */
};

/** @brief 空闲缓冲队列，音频任务从这里取缓冲。 */
static QueueHandle_t s_free_q = NULL;
/** @brief 待发送队列，后台任务从这里取缓冲。 */
static QueueHandle_t s_tx_q = NULL;
/** @brief 静态发送缓冲池。 */
static uint8_t (*s_bufs)[US_BUF_SIZE];
static unsigned s_buffer_count;
static uint8_t s_wifi_batch[US_WIFI_BATCH_FRAMES * US_BUF_SIZE];

/** @brief 帧序号，所有类型共用，单调递增。 */
static volatile uint32_t s_seq = 0;
/** @brief 成功入队帧数。 */
static volatile uint32_t s_rec = 0;
/** @brief 队列满丢弃帧数。 */
static volatile uint32_t s_drop = 0;
/** @brief USB 写入失败（超时/不足）帧数。 */
static volatile uint32_t s_tx_fail = 0;

static uint16_t command_crc16(const char *text, size_t length)
{
    uint16_t crc = 0;
    for (size_t i = 0; i < length; ++i) {
        crc ^= (uint16_t)(uint8_t)text[i] << 8;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

static int hex_value(char ch)
{
    if (ch >= '0' && ch <= '9') return ch-'0';
    if (ch >= 'a' && ch <= 'f') return ch-'a'+10;
    if (ch >= 'A' && ch <= 'F') return ch-'A'+10;
    return -1;
}

static bool decode_hex(const char *hex, char *text, size_t capacity, bool allow_empty)
{
    if (allow_empty && strcmp(hex, "-")==0) { text[0]='\0'; return true; }
    size_t length = strlen(hex);
    if (!length || length%2 || length/2 >= capacity) return false;
    for (size_t i=0; i<length/2; ++i) {
        int a=hex_value(hex[i*2]), b=hex_value(hex[i*2+1]);
        if (a<0 || b<0 || (a==0 && b==0)) return false;
        text[i]=(char)((a<<4)|b);
    }
    text[length/2]='\0';
    return true;
}

static bool parse_command(char *line, usb_stream_command_t *out)
{
    char *star = strchr(line, '*');
    if (!star || strlen(star + 1) != 4) return false;
    unsigned checksum = 0;
    int consumed = 0;
    if (sscanf(star + 1, "%4x%n", &checksum, &consumed) != 1 || consumed != 4 ||
        checksum != command_crc16(line, (size_t)(star - line))) return false;
    *star = '\0';
    unsigned long sequence = 0, ttl = 0;
    unsigned long long mask = 0;
    int recording = 0;
    int length = (int)strlen(line);
    memset(out, 0, sizeof(*out));
    char ssid_hex[65], password_hex[127], token[65];
    consumed = -1;
    if (sscanf(line, "AE1 %lu WIFI %64s %126s %64s%n", &sequence,
               ssid_hex, password_hex, token, &consumed)==4 && consumed==length) {
        if (!decode_hex(ssid_hex, out->ssid, sizeof(out->ssid), false) ||
            !decode_hex(password_hex, out->password, sizeof(out->password), true) || strlen(token)!=64)
            return false;
        for (int i=0; i<64; ++i) if (hex_value(token[i])<0) return false;
        memcpy(out->token, token, 65);
        out->kind=USB_COMMAND_WIFI_CONFIG;
        out->sequence=(uint32_t)sequence;
        return true;
    }
    consumed = -1;
    if (sscanf(line, "AE1 %lu KEEPALIVE%n", &sequence, &consumed) == 1 && consumed == length) {
        out->kind = USB_COMMAND_KEEPALIVE;
        out->sequence = (uint32_t)sequence;
        return true;
    }
    consumed = -1;
    if (sscanf(line, "AE1 %lu PING%n", &sequence, &consumed) == 1 && consumed == length) {
        out->kind = USB_COMMAND_PING;
    } else {
        consumed = -1;
        if (sscanf(line, "AE1 %lu REC %d%n", &sequence, &recording, &consumed) == 2 &&
            consumed == length && (recording == 0 || recording == 1)) {
            out->kind = USB_COMMAND_RECORD;
            out->recording = recording == 1;
        } else {
            consumed = -1;
            if (sscanf(line, "AE1 %lu MASK %llx %lu%n", &sequence, &mask, &ttl, &consumed) != 3 ||
                consumed != length || (mask >> 36) != 0 || ttl == 0 || ttl > 10000) return false;
            out->kind = USB_COMMAND_LED_MASK;
            out->led_mask = (uint64_t)mask;
            out->ttl_ms = (uint32_t)ttl;
        }
    }
    out->sequence = (uint32_t)sequence;
    return true;
}

bool usb_stream_poll_command(usb_stream_command_t *command)
{
    static uint8_t input[64];
    static int position = 0, available = 0;
    static char line[384];
    static size_t used = 0;
    static bool overflow = false;
    static bool previous_wifi = false;
    bool use_wifi = wifi_stream_connected();
    if (use_wifi != previous_wifi) {
        position=available=0; used=0; overflow=false; previous_wifi=use_wifi;
    }
    for (int budget = 0; budget < 128; ++budget) {
        if (position == available) {
            available = use_wifi ? wifi_stream_read(input, sizeof(input)) :
                                  usb_serial_jtag_read_bytes(input, sizeof(input), 0);
            position = 0;
            if (available <= 0) return false;
        }
        char ch = (char)input[position++];
        if (ch == '\r') continue;
        if (ch == '\n') {
            line[used] = '\0';
            bool valid = !overflow && used > 0 && parse_command(line, command);
            used = 0;
            overflow = false;
            if (valid) { command->from_wifi=use_wifi; return true; }
        } else if (used < sizeof(line) - 1 && !overflow) {
            line[used++] = ch;
        } else {
            overflow = true;
        }
    }
    return false;
}

/**
 * @brief USB 后台发送任务。
 *
 * 阻塞等待待发送队列，收到后写入 USB-Serial/JTAG，写完后归还缓冲。
 * 写入带超时，PC 端长时间不读取也不会把任务卡死。
 *
 * @param arg 未使用。
 */
static void usb_tx_task(void *arg)
{
    (void)arg;

    while (1) {
        uint8_t *buf = NULL;

        if (xQueueReceive(s_tx_q, &buf, portMAX_DELAY) != pdTRUE) {
            continue;
        }

        uint16_t len = (uint16_t)buf[US_HDR_SIZE - 2] |
                       ((uint16_t)buf[US_HDR_SIZE - 1] << 8);
        size_t total = US_HDR_SIZE + len;

        bool sent;
        unsigned frames = 1;
        if (wifi_stream_connected()) {
            memcpy(s_wifi_batch, buf, total);
            xQueueSend(s_free_q, &buf, 0);
            while (frames < US_WIFI_BATCH_FRAMES &&
                   xQueueReceive(s_tx_q, &buf, pdMS_TO_TICKS(10)) == pdTRUE) {
                uint16_t next_len = (uint16_t)buf[US_HDR_SIZE-2] |
                                    ((uint16_t)buf[US_HDR_SIZE-1] << 8);
                size_t bytes = US_HDR_SIZE + next_len;
                memcpy(s_wifi_batch+total, buf, bytes);
                total += bytes;
                frames++;
                xQueueSend(s_free_q, &buf, 0);
            }
            sent = wifi_stream_send(s_wifi_batch, total);
        } else {
            sent = usb_serial_jtag_write_bytes(buf, total, pdMS_TO_TICKS(US_TX_TIMEOUT_MS))==(int)total;
            xQueueSend(s_free_q, &buf, 0);
        }
        if (!sent) {
            s_tx_fail += frames;
        }
    }
}

/**
 * @brief 组装并投递一帧数据到发送队列。
 *
 * @param type    帧类型。
 * @param payload 负载指针，len 为 0 时可为 NULL。
 * @param len     负载字节数，不能超过 US_PAYLOAD_MAX。
 */
static void send_frame(uint8_t type, const uint8_t *payload, uint16_t len, bool control)
{
    if (len > US_PAYLOAD_MAX) {
        return;
    }

    uint16_t seq = (uint16_t)(s_seq++);
    uint8_t *buf = NULL;
    if (!control && uxQueueMessagesWaiting(s_free_q) <= US_CONTROL_RESERVE) {
        s_drop++;
        return;
    }
    if (xQueueReceive(s_free_q, &buf, 0) != pdTRUE) {
        /** @brief 缓冲池耗尽说明 PC 端消费速度跟不上，丢弃新帧保持实时性。 */
        s_drop++;
        return;
    }

    buf[0] = 0xA5;
    buf[1] = 0x5A;
    buf[2] = (uint8_t)(seq & 0xFF);
    buf[3] = (uint8_t)(seq >> 8);
    buf[4] = type;
    buf[5] = (uint8_t)(len & 0xFF);
    buf[6] = (uint8_t)(len >> 8);

    if (len > 0 && payload != NULL) {
        memcpy(buf + US_HDR_SIZE, payload, len);
    }

    if (xQueueSend(s_tx_q, &buf, 0) != pdTRUE) {
        s_drop++;
        xQueueSend(s_free_q, &buf, 0);
        return;
    }

    s_rec++;
}

void usb_stream_init(void)
{
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    /**
     * @brief 缓冲区大小有两个硬性约束（IDF 5.5 驱动校验）：
     *
     * 1. tx_buffer_size 必须大于最大帧（7 字节头 + 2060 字节负载）：
     *    usb_serial_jtag_write_bytes 把整帧一次性放入
     *    内部环形缓冲区，缓冲区小于帧长时写入会超时并丢弃整帧。
     * 2. rx_buffer_size 必须 > 64（USB_SER_JTAG_RX_MAX_SIZE，即
     *    USB 端点大小）：等于 64 会触发 ESP_ERR_INVALID_ARG，驱动
     *    安装失败，之后每次写入都返回 0，PC 端一帧都收不到。
     */
    cfg.tx_buffer_size = 8192;
    cfg.rx_buffer_size = 1024;

    esp_err_t err = usb_serial_jtag_driver_install(&cfg);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        ESP_LOGE(TAG, "usb_serial_jtag_driver_install failed: %s", esp_err_to_name(err));
    }

    /* Bounded native-audio backlog absorbs several seconds of Wi-Fi stalls. */
    s_buffer_count = US_PSRAM_QUEUE_LEN;
    s_bufs = heap_caps_malloc(s_buffer_count * US_BUF_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_bufs) {
        s_buffer_count = US_QUEUE_LEN;
        s_bufs = heap_caps_malloc(s_buffer_count * US_BUF_SIZE, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    }
    ESP_ERROR_CHECK(s_bufs ? ESP_OK : ESP_ERR_NO_MEM);
    s_free_q = xQueueCreate(s_buffer_count, sizeof(uint8_t *));
    s_tx_q = xQueueCreate(s_buffer_count, sizeof(uint8_t *));
    configASSERT(s_free_q && s_tx_q);

    for (unsigned i = 0; i < s_buffer_count; i++) {
        uint8_t *buf = s_bufs[i];
        xQueueSend(s_free_q, &buf, 0);
    }

    xTaskCreate(usb_tx_task, "usb_tx_task", 3072, NULL, 4, NULL);
    wifi_stream_init();
    ESP_LOGI(TAG, "usb stream ready, buffers=%u", s_buffer_count);
}

unsigned usb_stream_buffer_frames(void) { return s_buffer_count; }

void usb_stream_send_pcm(const int16_t *pcm, int n)
{
    send_frame(US_TYPE_PCM, (const uint8_t *)pcm, (uint16_t)(n * 2), false);
}

void usb_stream_send_direction(uint64_t sample_index, float angle, const float levels[4],
                               float delay_x, float delay_y)
{
    uint8_t payload[40];
    memcpy(payload, &sample_index, 8);
    memcpy(payload+8, &angle, 4);
    memcpy(payload+12, levels, 16);
    memcpy(payload+28, &delay_x, 4);
    memcpy(payload+32, &delay_y, 4);
    uint32_t a=1, b=0;
    for (int i=0; i<36; ++i) { a=(a+payload[i])%65521; b=(b+a)%65521; }
    uint32_t checksum=(b<<16)|a;
    memcpy(payload+36, &checksum, 4);
    send_frame(US_TYPE_DIRECTION, payload, sizeof(payload), false);
}

void usb_stream_send_raw(const float mic[4][256], uint64_t sample_index)
{
    uint8_t payload[US_PAYLOAD_MAX];
    int16_t samples[4*256];
    memcpy(payload, &sample_index, 8);
    for (int i = 0; i < 256; i++) {
        for (int ch = 0; ch < 4; ch++) {
            float v = fmaxf(-1.0f, fminf(32767.0f / 32768.0f, mic[ch][i]));
            int16_t sample = (int16_t)lrintf(v * 32768.0f);
            samples[i*4+ch] = sample;
        }
    }
    size_t encoded = 0;
    uint8_t type = US_TYPE_RAW;
    if (wifi_stream_connected()) {
        int32_t previous[4] = {0}, older[4] = {0};
        for (unsigned i = 0; i < 4*256; ++i) {
            unsigned ch = i%4;
            int32_t sample = samples[i];
            int32_t delta = sample - (2*previous[ch]-older[ch]);
            size_t needed = delta >= -127 && delta <= 127 ? 1 : 3;
            if (encoded+needed >= sizeof(samples)) { encoded = 0; break; }
            if (needed == 1) {
                payload[8+encoded++] = (uint8_t)(delta+127);
            } else {
                payload[8+encoded++] = 255;
                memcpy(payload+8+encoded, &samples[i], 2);
                encoded += 2;
            }
            older[ch] = previous[ch];
            previous[ch] = sample;
        }
        if (encoded) type = US_TYPE_RAW_DELTA;
    }
    if (!encoded) {
        memcpy(payload+8, samples, sizeof(samples));
        encoded = sizeof(samples);
    }
    size_t length = 8+encoded;
    /* Adler-32 protects raw frames against false sync after a partial USB write. */
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < length; i++) {
        a = (a + payload[i]) % 65521;
        b = (b + a) % 65521;
    }
    uint32_t checksum = (b << 16) | a;
    memcpy(payload + length, &checksum, 4);
    send_frame(type, payload, length+4, false);
}

void usb_stream_send_start(void)
{
    send_frame(US_TYPE_START, NULL, 0, true);
}

void usb_stream_send_end(void)
{
    send_frame(US_TYPE_END, NULL, 0, true);
}

void usb_stream_send_log(const char *fmt, ...)
{
    char text[256];

    va_list ap;
    va_start(ap, fmt);
    vsnprintf(text, sizeof(text), fmt, ap);
    va_end(ap);

    send_frame(US_TYPE_LOG, (const uint8_t *)text, (uint16_t)strlen(text),
               strncmp(text, "AE1 ACK ", 8) == 0);
}

void usb_stream_stats(uint32_t *rec_out, uint32_t *drop_out,
                      uint32_t *tx_fail_out, bool *connected_out)
{
    if (rec_out) *rec_out = s_rec;
    if (drop_out) *drop_out = s_drop;
    if (tx_fail_out) *tx_fail_out = s_tx_fail;
    if (connected_out) *connected_out = usb_serial_jtag_is_connected();
}
/***************************************************************END OF FILE****/
