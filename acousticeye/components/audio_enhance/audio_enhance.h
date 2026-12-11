#ifndef __AUDIO_ENHANCE_H
#define __AUDIO_ENHANCE_H

/**
 * @file audio_enhance.h
 * @brief 四麦克风录音增强接口。
 *
 * 利用声源定位得到的 GCC-PHAT 时延对四路麦克风做延时求和波束成形
 * 指向声源，再用维纳谱减法抑制环境噪声，输出增强后的单声道音频，
 * 供录音功能使用。不影响声源定位算法本身的配置与结果。
 */

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>
#include <stdint.h>

/** @brief 每帧输入/输出的采样点数，与声源定位每帧一致。 */
#define ENH_FRAME_SIZE 256

/**
 * @brief 增强模块内部诊断值（每帧更新），供 main.c 每秒打印。
 */
typedef struct {
    float in_rms;          /**< 四通道平均输入 RMS。 */
    float beam_rms;        /**< 波束求和后（AGC 前）RMS。 */
    float agc_gain;        /**< 当前 AGC 增益。 */
    float d0, d1, d2, d3;  /**< 四通道波束时延。 */
    int steer;             /**< 本帧是否更新波束指向。 */
    int quiet;             /**< 本帧是否为安静帧。 */
} enh_debug_t;

/** @brief 全局诊断实例，由 audio_enhance_process 每帧刷新。 */
extern enh_debug_t g_enh_dbg;

/**
 * @brief 初始化音频增强模块。
 *
 * 必须在 prepareWindow() 之后调用：ESP-DSP 旋转因子表全局只能初始化
 * 一次，prepareWindow() 中已用 512 点表同时服务声源定位 256 点 FFT
 * 与本模块 512 点 FFT，本函数不再重复初始化。
 */
void audio_enhance_init(void);

/**
 * @brief 处理一帧四通道麦克风数据，输出一帧增强后的单声道 PCM。
 *
 * @param mic            四通道麦克风数据，每通道 ENH_FRAME_SIZE 点，范围 -1~1。
 * @param delay_x        X 轴麦克风对 GCC-PHAT 时延，单位采样点（B 相对 A）。
 * @param delay_y        Y 轴麦克风对 GCC-PHAT 时延，单位采样点。
 * @param steering_valid 当前帧时延是否高置信（角度有效且无
 *                       low_confidence/weak_peak/clipped_delay 标志），
 *                       为 false 时波束指向保持不变，连续无效后缓慢回正。
 * @param out            输出缓冲区，写入 ENH_FRAME_SIZE 个 int16 采样。
 * @return int 输出采样点数，固定为 ENH_FRAME_SIZE。
 */
int audio_enhance_process(const float mic[4][ENH_FRAME_SIZE],
                          float delay_x, float delay_y,
                          bool steering_valid, int16_t *out);

#ifdef __cplusplus
}
#endif

#endif /* __AUDIO_ENHANCE_H */
/***************************************************************END OF FILE****/
