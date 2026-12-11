#include <stdio.h>
#include <stdbool.h>
#include <stdarg.h>
#include <math.h>
#include "sdkconfig.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "driver/gpio.h"
#include "esp_timer.h"

#include "calc_direction.h"
#include "audio_enhance.h"
#include "usb_stream.h"
#include "wifi_stream.h"
#include "ws2812.h"

/**
 * @file main.c
 * @brief AcousticEye 应用入口。
 *
 * 本文件负责把声源定位算法、WS2812 方向指示灯和录音增强链路串联起来：
 * 1. 初始化四通道麦克风采集；
 * 2. 待机只排空 I2S 数据并处理 BOOT / 主机命令，不定位、不增强；
 * 3. BOOT 开始后计算 GCC-PHAT 方向并更新方向灯；
 * 4. 默认发送四麦原始数据，由 PC 逐方向定位、增强及保存；
 *    兼容单路模式在板端增强后发送 PCM；
 * 5. 再按 BOOT 停止，清除方向和告警灯，返回待机。
 */

/** @brief 录音按键：板载 BOOT 键（KEY0），按下为低电平。 */
#define REC_KEY_GPIO         GPIO_NUM_0
/** @brief 录音状态指示灯：36 颗 LED 中最后一颗，蓝色表示录音中。 */
#define REC_LED_INDEX        35
/** @brief 按键消抖帧数，约 10 帧 x 5.33ms ≈ 53ms。 */
#define REC_KEY_DEBOUNCE_CNT 10

/** @brief 方向灯连续同一方向多少帧后采纳为波束方向（≈80ms）。 */
#define STEER_VOTE_FRAMES    15
/** @brief 灯带渲染最小间隔（微秒）：RMT 电流尖峰会被麦克风拾入。 */
#define LED_RENDER_INTERVAL_US 500000
/** @brief 角度串口输出上限 20 Hz，避免逐帧 printf 阻塞实时音频任务。 */
#define ANGLE_LOG_INTERVAL_US 50000

/**
 * @brief 四路麦克风采样缓存。
 *
 * 第一维表示麦克风通道，第二维表示当前处理帧内的采样点。
 * 数组长度必须与 calc_direction.h 中的 PDM_SAMPLE_SIZE 保持一致。
 */
float i2s_mic_data[4][PDM_SAMPLE_SIZE] = {0};

/**
 * @brief 兼容旧接口保留的 I2C 寄存器数据缓存。
 */
extern uint8_t I2CRegData[8];

/** @brief 是否处于录音状态。 */
static bool s_recording = false;
static uint64_t s_record_sample = 0;

/** @brief 诊断用帧计数与增强输出 RMS。 */
static uint32_t s_frame_cnt = 0;
static float s_pcm_rms = 0.0f;

/**
 * @brief 计算一帧 int16 PCM 的去直流 RMS，用于每秒诊断输出。
 */
#ifndef CONFIG_ACOUSTICEYE_MULTI_SOURCE
static float calc_pcm_rms(const int16_t *x, int len)
{
    float mean = 0.0f;
    for (int i = 0; i < len; i++) {
        mean += (float)x[i];
    }
    mean /= (float)len;

    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        float d = (float)x[i] - mean;
        sum += d * d;
    }
    return sqrtf(sum / (float)len) / 32768.0f;
}
#endif

/**
 * @brief 应用日志：同时输出到 UART0（CH340 口）和 USB 数据流。
 *
 * PC 端 record_wav.py 会把 USB 数据流中的日志帧打印出来，
 * 这样只接 USB_SLAVE 口也能看到诊断信息。
 *
 * @param fmt printf 风格格式串。
 * @param ... 可变参数。
 */
static void app_log(const char *fmt, ...)
{
    char buf[256];
    va_list ap;

    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    printf("%s\n", buf);
    usb_stream_send_log("%s", buf);
}

/**
 * @brief 录音按键消抖扫描。
 *
 * 按键电平连续保持 REC_KEY_DEBOUNCE_CNT 帧后确认状态翻转，
 * 只在产生“按下沿”时返回 true。
 *
 * @return bool 本次调用是否检测到一次新的按下沿。
 */
static bool rec_key_pressed(void)
{
    static int stable_cnt = 0;
    static bool prev_state = false;  /**< false 表示未按下。 */

    bool low = (gpio_get_level(REC_KEY_GPIO) == 0);

    if (low == prev_state) {
        stable_cnt = 0;
        return false;
    }

    if (++stable_cnt >= REC_KEY_DEBOUNCE_CNT) {
        stable_cnt = 0;
        prev_state = low;
        return low;  /**< 只在按下沿返回 true。 */
    }

    return false;
}

/** @brief 当前方向灯下标；无效时 s_dir_led_valid 为 false。 */
static uint32_t s_dir_led = LED_STRIP_LED_COUNT;
static bool s_dir_led_valid = false;
static bool s_fault_led_mode = false;
static uint64_t s_fault_led_mask = 0;
static int64_t s_fault_led_expires_us = 0;

/** @brief 渲染限频状态：RMT 传输的电流尖峰会被同板麦克风拾入
 *  （沙沙声），渲染限到最快每 500ms 一次，期间的变化先记 dirty。 */
static int64_t s_last_render_us = -1000000;
static bool s_led_dirty = false;

/**
 * @brief 按当前状态完整重绘灯带（带 500ms 限频）。
 *
 * 注意两点：
 * 1. 不用 ws2812_clear()——led_strip 的 RMT 后端 clear 内部会调用
 *    refresh()，与 show() 叠加成两次 RMT 传输，单帧处理超预算；
 * 2. 灯珠降亮度——LED 点亮的电流尖峰越小，串扰进麦克风的噪声越弱。
 */
static void render_leds(void)
{
    int64_t now = esp_timer_get_time();
    if (now - s_last_render_us < LED_RENDER_INTERVAL_US) {
        s_led_dirty = true;
        return;
    }
    s_last_render_us = now;
    s_led_dirty = false;

    for (uint32_t i = 0; i < LED_STRIP_LED_COUNT; i++) {
        ws2812_ctrl(i, 0, 0, 0);
    }
    if (!s_fault_led_mode && s_dir_led_valid && s_dir_led < LED_STRIP_LED_COUNT) {
        ws2812_ctrl(s_dir_led, 80, 0, 0);
    }
    for (uint32_t i = 0; i < LED_STRIP_LED_COUNT; ++i) {
        if (s_fault_led_mode && (s_fault_led_mask & (1ULL << i))) {
            ws2812_ctrl(i, 120, 0, 0);
        }
    }
    if (s_recording && !(s_fault_led_mode && (s_fault_led_mask & (1ULL << REC_LED_INDEX)))) {
        ws2812_ctrl(REC_LED_INDEX, 0, 0, 120);
    }
    ws2812_show();
}

static void set_recording(bool enabled)
{
    if (enabled == s_recording) return;
    s_recording = enabled;
    s_dir_led_valid = false;
    s_fault_led_mask = 0;
    s_fault_led_expires_us = 0;
    if (enabled) {
        s_record_sample = 0;
        usb_stream_send_start();
    } else {
        usb_stream_send_end();
    }
    app_log("recording %s", enabled ? "start" : "stop");
    render_leds();
}

static void poll_host_commands(void)
{
    usb_stream_command_t command;
    for (int count = 0; count < 4 && usb_stream_poll_command(&command); ++count) {
        if (command.kind == USB_COMMAND_KEEPALIVE) {
            continue; // No reply, LED change, logging, or record-state transition.
        } else if (command.kind == USB_COMMAND_WIFI_CONFIG) {
            if (s_recording || command.from_wifi) {
                app_log("AE1 ACK %lu ERR WIFI_STOP_AND_USE_USB", (unsigned long)command.sequence);
            } else {
                esp_err_t error = wifi_stream_configure(command.ssid, command.password, command.token);
                app_log("AE1 ACK %lu %s WIFI %s", (unsigned long)command.sequence,
                        error==ESP_OK ? "OK" : "ERR", esp_err_to_name(error));
            }
        } else if (command.kind == USB_COMMAND_RECORD) {
            set_recording(command.recording);
            app_log("AE1 ACK %lu OK REC %d", (unsigned long)command.sequence, s_recording ? 1 : 0);
        } else if (command.kind == USB_COMMAND_LED_MASK) {
            /* A late model reply must not relight a stopped session. */
            uint64_t mask = s_recording ? command.led_mask : 0;
            bool changed = !s_fault_led_mode || s_fault_led_mask != mask;
            s_fault_led_mode = true;
            s_fault_led_mask = mask;
            s_fault_led_expires_us = esp_timer_get_time() + (int64_t)command.ttl_ms * 1000;
            if (changed) render_leds();
            app_log("AE1 ACK %lu OK MASK %09llX", (unsigned long)command.sequence,
                    (unsigned long long)s_fault_led_mask);
        } else {
            char ip[16];
            char wifi_status[140];
            wifi_stream_ip(ip, sizeof(ip));
            wifi_stream_status(wifi_status, sizeof(wifi_status));
            app_log("AE1 ACK %lu OK PING proto=1 ip=%s port=%d %s buffers=%u", (unsigned long)command.sequence,
                    ip, ACOUSTICEYE_WIFI_PORT, wifi_status, usb_stream_buffer_frames());
        }
    }
    if (s_fault_led_mask && esp_timer_get_time() >= s_fault_led_expires_us) {
        s_fault_led_mask = 0;
        render_leds();
        app_log("AE1 LED_EXPIRED");
    }
}

/**
 * @brief 打印 USB 数据流发送诊断信息，约每秒一次。
 */
static void print_stream_stats_1s(void)
{
    static TickType_t last_tick = 0;
    static uint32_t last_frame_cnt = 0;
    static float mic_rms_smooth = 0.0f;
    static float out_rms_smooth = 0.0f;
    TickType_t now = xTaskGetTickCount();

    if (s_recording && s_record_sample == ENH_FRAME_SIZE) {
        last_tick = now;
        last_frame_cnt = s_frame_cnt;
        mic_rms_smooth = out_rms_smooth = 0.0f;
        return;
    }

    if ((now - last_tick) < pdMS_TO_TICKS(1000)) {
        return;
    }
    last_tick = now;
    if (!s_recording) {
        /* Keep the Wi-Fi receiver alive without measuring idle sound. */
        last_frame_cnt = s_frame_cnt;
        app_log("diag: standby");
        return;
    }

    /** @brief 帧率与增强前后 RMS 诊断：fps 应稳定在 187 左右，
     *         mic/out 分别显示增强前后的音量。 */
    uint32_t fps = s_frame_cnt - last_frame_cnt;
    last_frame_cnt = s_frame_cnt;
    float mic_rms = calcRawLevel();
    mic_rms_smooth += 0.2f * (mic_rms - mic_rms_smooth);
    out_rms_smooth += 0.2f * (s_pcm_rms - out_rms_smooth);

    uint32_t rec = 0, drop = 0, tx_fail = 0;
    bool connected = false;
    usb_stream_stats(&rec, &drop, &tx_fail, &connected);

    app_log("diag: rec=%lu dr=%lu tf=%lu usb=%d rec_en=%d "
            "fps=%lu mic=%.5f out=%.5f agc=%.2f",
            (unsigned long)rec, (unsigned long)drop, (unsigned long)tx_fail,
            connected ? 1 : 0, s_recording ? 1 : 0,
            (unsigned long)fps, mic_rms_smooth, out_rms_smooth,
            g_enh_dbg.agc_gain);
}

/**
 * @brief 音频定位 + 录音增强主任务。
 *
 * @param arg FreeRTOS 任务参数，本任务未使用。
 *
 * 任务流程：
 * 1. 初始化 ES7210 + I2S 四通道麦克风；
 * 2. 初始化 FFT 窗函数、活动阈值和传输；
 * 3. 持续排空 I2S 数据，扫描 BOOT / 主机命令；
 * 4. 待机直接跳过处理；开始时重置上场状态，再定位、增强及发送；
 * 5. 方向灯和音频诊断仅在录音中更新。
 *
 * 循环节奏由 I2S 阻塞读决定（256 点 / 48kHz ≈ 5.33ms 一帧），
 * 不再额外加延时，保证连续采样不丢帧、录音不撕裂。
 */
static void audio_task(void *arg)
{
    (void)arg;

    initI2SMics();
    prepareWindow(48000.0f);

    /**
     * @brief 设置声音活动阈值。
     *
     * 数值越低越容易触发定位，但环境底噪也更容易进入 GCC-PHAT 计算。
     * 当前 -2.7f 偏向调试时更容易触发。
     */
    setActivityValue(-2.7f);

    usb_stream_init();

    /** @brief 配置录音按键：BOOT 键（KEY0），按下为低，内部上拉。 */
    gpio_config_t rec_key_conf = {
        .pin_bit_mask = (1ULL << REC_KEY_GPIO),
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    gpio_config(&rec_key_conf);

#ifndef CONFIG_ACOUSTICEYE_MULTI_SOURCE
    int16_t pcm_out[ENH_FRAME_SIZE];
    calc_debug_info_t debug_info;
#endif

#ifdef CONFIG_ACOUSTICEYE_MULTI_SOURCE
    app_log("AcousticEye raw 4ch ready: use record_sources.py; KEY0 starts/stops");
#else
    app_log("AcousticEye ready: press KEY0 to start/stop recording");
#endif

    /** @brief 波束方向稳定确认的投票状态。 */
#ifndef CONFIG_ACOUSTICEYE_MULTI_SOURCE
    static int s_steer_votes = 0;
    static int s_steer_last_qx = -9999;
    static int s_steer_last_qy = -9999;
#endif

#ifndef CONFIG_ACOUSTICEYE_MULTI_SOURCE
    int cnt = 0;
    int64_t last_angle_log_us = -ANGLE_LOG_INTERVAL_US;
    int64_t last_direction_packet_us = 0;
#endif
    bool was_wifi_connected = false;
    while (1) {
        bool wifi_connected = wifi_stream_connected();
        if (was_wifi_connected && !wifi_connected) {
            set_recording(false);
        }
        was_wifi_connected = wifi_connected;
        poll_host_commands();
        /**
         * @brief 读帧失败（I2S 错误/短读）时跳过本帧处理，
         *        短暂等待后重试，防止错误状态下空转把 CPU 和 USB 打满。
         */
        if (!i2s_read_mics()) {
            vTaskDelay(pdMS_TO_TICKS(1));
            continue;
        }

        /* Scan before processing: a stop must not emit one more audio frame. */
        if (rec_key_pressed()) {
            set_recording(!s_recording);
        }
        if (!s_recording) {
            /* I2S keeps draining so BOOT never starts with queued idle audio. */
            print_stream_stats_1s();
            if (s_led_dirty) render_leds();
            continue;
        }

        if (s_record_sample == 0) {
#ifndef CONFIG_ACOUSTICEYE_MULTI_SOURCE
            resetCalcState();
            /* Shared FFT tables were prepared once at startup. */
            audio_enhance_init();
            s_steer_votes = 0;
            s_steer_last_qx = s_steer_last_qy = -9999;
            cnt = 0;
            last_angle_log_us = -ANGLE_LOG_INTERVAL_US;
            last_direction_packet_us = 0;
#endif
        }

#ifndef CONFIG_ACOUSTICEYE_MULTI_SOURCE
        /**
         * @brief 计算稳定后的声源角度。
         *
         * calcAngle() 只在通过响度、峰值、峰值比和角度稳定性检查后返回
         * 0~360 度角度；否则返回 -1。
         */
        float angle = calcAngle();

        /**
         * @brief 读取本帧定位调试信息，取 GCC-PHAT 时延供录音波束成形使用。
         *
         * 只有角度有效且无低置信标志的帧才更新波束指向，防止
         * 不稳定角度把波束锁到反射方向上导致梳状滤波失真。
         */
        getCalcDebugInfo(&debug_info);
        bool steer_raw = (debug_info.angle_final >= 0.0f) &&
                         !debug_info.low_confidence &&
                         !debug_info.weak_peak &&
                         !debug_info.clipped_delay;

        /**
         * @brief 波束方向稳定确认：音乐等复杂声源会让 GCC 时延在
         *        直达声与反射之间来回摆动，直接采纳会造成波束方向
         *        频繁翻转——高频被梳状滤波抵消、波形断裂（听感发炸）。
         *        只有同一方向（0.5 采样点量化）连续 15 帧 ≈ 80ms
         *        保持不变才允许更新波束，摆动过快的方向被冻结。
         */
        int qx = (int)lrintf(debug_info.delay_ew * 2.0f);
        int qy = (int)lrintf(debug_info.delay_ns * 2.0f);
        if (!steer_raw) {
            s_steer_votes = 0;
            s_steer_last_qx = -9999;
            s_steer_last_qy = -9999;
        } else if (qx == s_steer_last_qx && qy == s_steer_last_qy) {
            if (s_steer_votes < STEER_VOTE_FRAMES) s_steer_votes++;
        } else {
            s_steer_votes = 1;
            s_steer_last_qx = qx;
            s_steer_last_qy = qy;
        }
        bool steering_ok = steer_raw && (s_steer_votes >= STEER_VOTE_FRAMES);

        /** @brief 波束成形 + 维纳谱减增强，输出 48kHz 单声道 PCM。 */
        audio_enhance_process(i2s_mic_data,
                              debug_info.delay_ew, debug_info.delay_ns,
                              steering_ok, pcm_out);
#endif

        /** @brief 统计帧率与增强输出 RMS，供每秒诊断输出。 */
        s_frame_cnt++;
#ifndef CONFIG_ACOUSTICEYE_MULTI_SOURCE
        s_pcm_rms = calc_pcm_rms(pcm_out, ENH_FRAME_SIZE);
#endif

        /** @brief 此处已经处于录音状态，发送当前帧。 */
#ifdef CONFIG_ACOUSTICEYE_MULTI_SOURCE
        usb_stream_send_raw(i2s_mic_data, s_record_sample);
#else
        usb_stream_send_pcm(pcm_out, ENH_FRAME_SIZE);
#endif
        s_record_sample += ENH_FRAME_SIZE;
#ifndef CONFIG_ACOUSTICEYE_MULTI_SOURCE
        int64_t packet_time = esp_timer_get_time();
        if (packet_time-last_direction_packet_us >= 200000) {
            usb_stream_send_direction(s_record_sample, angle, debug_info.raw_levels,
                                       debug_info.delay_ew, debug_info.delay_ns);
            last_direction_packet_us = packet_time;
        }

        if (angle >= 0.0f) {
            int64_t now_us = esp_timer_get_time();
            if (now_us - last_angle_log_us >= ANGLE_LOG_INTERVAL_US) {
                printf("angle: %.1f deg\n", angle);
                last_angle_log_us = now_us;
            }

            /**
             * @brief 将角度映射到 36 颗 LED。
             *
             * 每颗 LED 大约表示 10 度方向，超过范围时钳制到最后一颗。
             * 只在方向真正变化时渲染：WS2812 锁存显示无需周期重刷，
             * 且 RMT 电流尖峰会被麦克风拾入（沙沙声）。
             */
            uint32_t wsnumber = (uint32_t)(angle / 10.0f) % 36;
            if (wsnumber >= LED_STRIP_LED_COUNT) {
                wsnumber = LED_STRIP_LED_COUNT - 1;
            }
            if (!s_dir_led_valid || wsnumber != s_dir_led) {
                s_dir_led = wsnumber;
                s_dir_led_valid = true;
                if (!s_fault_led_mode) render_leds();
            }
            cnt = 0;
        } else {
            cnt++;
            if (cnt >= 50) {
                if (s_dir_led_valid) {
                    s_dir_led_valid = false;
                    if (!s_fault_led_mode) render_leds();
                }
                cnt = 0;
            }
        }
#endif

        print_stream_stats_1s();

        /** @brief 限频窗口内发生过的显示变化，到点补刷一次。 */
        if (s_led_dirty) {
            render_leds();
        }

        /**
         * @brief 主循环不再加延时：I2S 阻塞读按 5.33ms/帧节流，
         *        额外延时会造成 DMA 溢出丢帧，录音时表现为声音撕裂。
         */
    }
}

/**
 * @brief ESP-IDF 应用入口。
 *
 * 初始化 WS2812 灯带后创建音频定位任务。
 */
void app_main(void)
{
    ws2812_init();
    xTaskCreate(audio_task, "audio_task", 12288, NULL, 5, NULL);
}
