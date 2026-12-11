#include <math.h>
#include <string.h>

#include "esp_dsp.h"
#include "esp_log.h"

#include "audio_enhance.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

/**
 * @file audio_enhance.c
 * @brief 四麦克风录音增强实现。
 *
 * 处理链路（全部在频域完成，48 kHz 采样率）：
 * 1. 以 512 点 FFT、50% 重叠保存上一帧输入，Hann 窗分析与重叠相加
 *    合成，帧边界无缝衔接，避免声音撕裂；
 * 2. 利用声源定位的 GCC-PHAT 时延（X/Y 轴各一对麦克风，按阵列中心
 *    对称分配）对四通道频谱做分数时延移相，实现延时求和波束成形，
 *    增强声源方向的声音、抑制其他方向干扰；
 * 3. 对波束输出做维纳谱减：噪声谱只在安静帧（四通道平均 RMS 低于
 *    门限）更新——绝不根据“角度是否有效”更新，防止不稳定角度帧把
 *    音乐/语音学进噪声模型导致输出被压成静音；
 * 4. 输出端慢速 AGC 提升音量，配合峰值保护防止削顶失真。
 *
 * 注意：FFT 数据缓冲区必须 16 字节对齐——S3 上 ESP-DSP 的 FFT 内核
 * 使用 ee.ldf.64/ee.stf.64 向量访存，未对齐时静默读写错位数据，
 * 表现为 FFT 输出出现巨大垃圾值（inf/NaN），录音整段静音。
 */

static const char *TAG = "audio_enhance";

/* ===================== 调音旋钮 ===================== */
/** @brief 处理 FFT 长度（为帧长的 2 倍，50% 重叠）。 */
#define ENH_FFT_SIZE          512
/** @brief 采样率，单位 Hz。 */
#define ENH_SAMPLE_RATE       48000.0f

/** @brief 波束时延 EMA 平滑系数，越大响应越快、越小越稳。 */
#define ENH_DELAY_EMA         0.30f
/** @brief 时延连续无效多少帧后开始向 0 回退，防止反射锁向。 */
#define ENH_STEER_HOLD_FRAMES 50
/** @brief 时延回退每帧衰减系数。 */
#define ENH_DELAY_DECAY       0.95f
/** @brief 波束时延绝对上限（采样点）。
 *  物理上限约 7（5cm 间距），收紧到 4 减小梳状滤波深度：
 *  时延越大，波束移相后高频抵消越明显，听感越“炸”。 */
#define ENH_DELAY_MAX_SAMPLES 4.0f

/** @brief 噪声谱更新门控：四通道平均 RMS 低于该值时认为是安静帧。 */
#define ENH_QUIET_RMS         0.002f
/** @brief 噪声功率谱更新平滑系数，越小噪声估计越慢越稳。 */
#define ENH_NOISE_ALPHA       0.05f
/** @brief 维纳过减因子，1.0 为经典谱减，越大降噪越狠。 */
#define ENH_WIENER_OVERSUB    1.0f
/** @brief 维纳增益下限，保留部分残留避免“音乐噪声”和语音断裂。
 *  注意：分频段把高频下限压到 0.04 会产生“音乐噪声”（沙沙/啁啾伪影），
 *  已改回统一 0.25，高频噪声改由输出端恒定一阶滚降处理。 */
#define ENH_WIENER_FLOOR      0.25f
/** @brief 输出高频滚降截止频率：一阶低通 -3dB 点（恒定滤波，无伪影）。 */
#define ENH_HF_SHELF_FC_HZ    8000.0f
/** @brief 维纳增益平滑系数（攻击速度）。 */
#define ENH_GAIN_ATTACK       0.25f

/** @brief 输出 AGC 目标 RMS（相对满幅）。
 *  0.25（-12dBFS）给峰值留约 12dB 余量；0.6 是链路修复前的旧值，
 *  修复后会导致峰值频繁触限幅器，听感发炸。 */
#define ENH_AGC_TARGET_RMS    0.25f
/** @brief 帧 RMS 低于该值时不更新 AGC，防止静音把增益顶上天；
 *  实测静音段增强输出约 0.015~0.03（含嘶嘶），门限提到 0.02。 */
#define ENH_AGC_UPDATE_RMS    0.02f
/** @brief AGC 增益下限。 */
#define ENH_AGC_GAIN_MIN      0.5f
/** @brief AGC 增益上限。 */
#define ENH_AGC_GAIN_MAX      6.0f
/** @brief AGC 增益 EMA 系数，越小动作越慢越自然。 */
#define ENH_AGC_EMA           0.02f
/** @brief 输出峰值保护门限，超过即整帧等比压回，防止削顶失真。 */
#define ENH_PEAK_LIMIT        0.98f

/** @brief Hann 分析窗，周期形式保证 50% 重叠相加恒为 1。 */
static float s_window[ENH_FFT_SIZE] __attribute__((aligned(16)));
/** @brief 上一帧输入，与当前帧拼成 512 点分析帧。 */
static float s_hist[4][ENH_FRAME_SIZE] __attribute__((aligned(16)));
/** @brief 重叠相加合成中上一半 IFFT 结果。 */
static float s_ola_tail[ENH_FRAME_SIZE] __attribute__((aligned(16)));

/** @brief 复数 FFT 工作缓存，实部虚部交错。 */
static float s_fft_buf[ENH_FFT_SIZE * 2] __attribute__((aligned(16)));
/** @brief 四通道复数频谱，实部虚部交错。 */
static float s_spec[4][ENH_FFT_SIZE * 2] __attribute__((aligned(16)));

/** @brief 估计的噪声功率谱。 */
static float s_noise_pow[ENH_FFT_SIZE];
/** @brief 平滑后的维纳增益谱。 */
static float s_gain[ENH_FFT_SIZE];
/** @brief 平滑后的四通道波束时延，单位采样点。 */
static float s_delay[4];
/** @brief 时延连续无效帧计数。 */
static uint32_t s_invalid_frames = 0;
/** @brief 输出 AGC 当前增益。 */
static float s_agc_gain = 1.0f;
static float s_shelf_state = 0.0f;

/** @brief 全局诊断实例，每帧刷新，供 main.c 每秒打印。 */
enh_debug_t g_enh_dbg = {0};

/**
 * @brief 去直流后计算 RMS。
 *
 * @param x   输入数组。
 * @param len 数组长度。
 * @return float 去直流 RMS。
 */
static float calc_rms_local(const float *x, int len)
{
    float mean = 0.0f;

    for (int i = 0; i < len; i++) {
        mean += x[i];
    }
    mean /= (float)len;

    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        float d = x[i] - mean;
        sum += d * d;
    }
    return sqrtf(sum / (float)len);
}

/**
 * @brief 生成周期 Hann 窗。
 *
 * 周期 Hann 窗在 50% 重叠相加时恒为 1，保证合成端无幅度纹波。
 */
static void make_hann_window(void)
{
    float tmp = 2.0f * (float)M_PI / (float)ENH_FFT_SIZE;

    for (int i = 0; i < ENH_FFT_SIZE; i++) {
        s_window[i] = 0.5f - 0.5f * cosf((float)i * tmp);
    }
}

void audio_enhance_init(void)
{
    make_hann_window();

    memset(s_hist, 0, sizeof(s_hist));
    memset(s_ola_tail, 0, sizeof(s_ola_tail));
    memset(s_fft_buf, 0, sizeof(s_fft_buf));
    memset(s_spec, 0, sizeof(s_spec));
    memset(s_delay, 0, sizeof(s_delay));

    for (int k = 0; k < ENH_FFT_SIZE; k++) {
        /** @brief 初始噪声谱给一个很小的值，避免谱减除以零。 */
        s_noise_pow[k] = 1e-7f;
        s_gain[k] = 1.0f;
    }

    s_invalid_frames = 0;
    s_agc_gain = 1.0f;
    s_shelf_state = 0.0f;
    memset(&g_enh_dbg, 0, sizeof(g_enh_dbg));

    ESP_LOGI(TAG, "audio enhance ready (beamform + wiener + agc)");
}

int audio_enhance_process(const float mic[4][ENH_FRAME_SIZE],
                          float delay_x, float delay_y,
                          bool steering_valid, int16_t *out)
{
    /* ============ 1. 波束时延更新 ============ */
    float avg_rms = 0.0f;
    for (int ch = 0; ch < 4; ch++) {
        avg_rms += calc_rms_local(mic[ch], ENH_FRAME_SIZE);
    }
    avg_rms *= 0.25f;

    g_enh_dbg.in_rms = avg_rms;
    g_enh_dbg.steer = steering_valid ? 1 : 0;
    g_enh_dbg.quiet = (avg_rms < ENH_QUIET_RMS) ? 1 : 0;

    /**
     * @brief 只有高置信帧才更新波束指向；按阵列中心对称分配时延，
     *        每个麦克风对以其中点为参考，方向正确且无公共偏移。
     */
    if (steering_valid) {
        float t[4] = {
            -0.5f * delay_x,
             0.5f * delay_x,
            -0.5f * delay_y,
             0.5f * delay_y,
        };

        for (int ch = 0; ch < 4; ch++) {
            if (t[ch] > ENH_DELAY_MAX_SAMPLES) t[ch] = ENH_DELAY_MAX_SAMPLES;
            if (t[ch] < -ENH_DELAY_MAX_SAMPLES) t[ch] = -ENH_DELAY_MAX_SAMPLES;
            s_delay[ch] += ENH_DELAY_EMA * (t[ch] - s_delay[ch]);
        }
        s_invalid_frames = 0;
        g_enh_dbg.d0 = s_delay[0];
        g_enh_dbg.d1 = s_delay[1];
        g_enh_dbg.d2 = s_delay[2];
        g_enh_dbg.d3 = s_delay[3];
    } else if (++s_invalid_frames > ENH_STEER_HOLD_FRAMES) {
        /** @brief 长时间无高置信方向时缓慢回正，退化为正向求和。 */
        for (int ch = 0; ch < 4; ch++) {
            s_delay[ch] *= ENH_DELAY_DECAY;
        }
    }

    /* ============ 2. 加窗 FFT：上一帧 + 当前帧拼成 512 点 ============ */
    for (int ch = 0; ch < 4; ch++) {
        for (int i = 0; i < ENH_FRAME_SIZE; i++) {
            float v = s_hist[ch][i];
            s_fft_buf[2 * i] = v * s_window[i];
            s_fft_buf[2 * i + 1] = 0.0f;
        }
        for (int i = 0; i < ENH_FRAME_SIZE; i++) {
            float v = mic[ch][i];
            int idx = ENH_FRAME_SIZE + i;
            s_fft_buf[2 * idx] = v * s_window[idx];
            s_fft_buf[2 * idx + 1] = 0.0f;
        }

        dsps_fft2r_fc32(s_fft_buf, ENH_FFT_SIZE);
        dsps_bit_rev_fc32(s_fft_buf, ENH_FFT_SIZE);

        memcpy(s_spec[ch], s_fft_buf, sizeof(s_fft_buf));
        memcpy(s_hist[ch], mic[ch], sizeof(mic[ch]));
    }

    /* ============ 3. 分数时延移相求和（延时求和波束成形） ============ */
    memset(s_fft_buf, 0, sizeof(s_fft_buf));

    for (int ch = 0; ch < 4; ch++) {
        /** @brief 每个 bin 的相位增量，用复指数递推避免逐点三角函数。
         *         补偿时移：y[n] = x[n + τ] ↔ X[k]·e^(+j·2π·k·τ/N)，
         *         到达较早的通道（τ 为负）被整体延后、较晚的提前。 */
        float dphi = 2.0f * (float)M_PI * s_delay[ch] / (float)ENH_FFT_SIZE;
        float c0 = cosf(dphi);
        float s0 = sinf(dphi);
        float cr = 1.0f;
        float ci = 0.0f;

        for (int k = 0; k < ENH_FFT_SIZE; k++) {
            float re = s_spec[ch][2 * k];
            float im = s_spec[ch][2 * k + 1];

            /** @brief X[k] *= e^(j·k·dphi)，即 e^(j·2π·k·τ/N) 移相。 */
            float nr = re * cr - im * ci;
            float ni = re * ci + im * cr;

            s_fft_buf[2 * k] += nr;
            s_fft_buf[2 * k + 1] += ni;

            float cr_next = cr * c0 - ci * s0;
            ci = cr * s0 + ci * c0;
            cr = cr_next;
        }
    }

    /* ============ 4. 维纳谱减 ============ */
    float pow_spec[ENH_FFT_SIZE];
    for (int k = 0; k < ENH_FFT_SIZE; k++) {
        float re = s_fft_buf[2 * k];
        float im = s_fft_buf[2 * k + 1];
        pow_spec[k] = re * re + im * im;
    }

    /**
     * @brief 噪声谱只在安静帧更新，与角度有效性无关：
     *        角度滤波不稳定时的音乐帧如果被学进噪声模型，
     *        后续增益会被压到下限导致整段录音静音。
     */
    if (avg_rms < ENH_QUIET_RMS) {
        for (int k = 0; k < ENH_FFT_SIZE; k++) {
            s_noise_pow[k] += ENH_NOISE_ALPHA * (pow_spec[k] - s_noise_pow[k]);
        }
    }

    /** @brief 计算维纳增益并平滑，温和参数避免音乐噪声与语音断裂。 */
    for (int k = 0; k < ENH_FFT_SIZE; k++) {
        float p = pow_spec[k];
        if (p < 1e-12f) p = 1e-12f;

        float g_inst = (p - ENH_WIENER_OVERSUB * s_noise_pow[k]) / p;
        if (g_inst < ENH_WIENER_FLOOR) g_inst = ENH_WIENER_FLOOR;
        if (g_inst > 1.0f) g_inst = 1.0f;

        s_gain[k] += ENH_GAIN_ATTACK * (g_inst - s_gain[k]);

        s_fft_buf[2 * k] *= s_gain[k];
        s_fft_buf[2 * k + 1] *= s_gain[k];
    }

    /* ============ 5. IFFT：共轭 + FFT + 缩放 ============ */
    for (int k = 0; k < ENH_FFT_SIZE; k++) {
        s_fft_buf[2 * k + 1] = -s_fft_buf[2 * k + 1];
    }
    dsps_fft2r_fc32(s_fft_buf, ENH_FFT_SIZE);
    dsps_bit_rev_fc32(s_fft_buf, ENH_FFT_SIZE);

    /* ============ 6. 50% 重叠相加合成 ============ */
    float out_float[ENH_FRAME_SIZE];
    for (int i = 0; i < ENH_FRAME_SIZE; i++) {
        out_float[i] = s_ola_tail[i] + s_fft_buf[2 * i] / (float)ENH_FFT_SIZE;
        s_ola_tail[i] = s_fft_buf[2 * (ENH_FRAME_SIZE + i)] / (float)ENH_FFT_SIZE;
    }

    /**
     * @brief 高频滚降：一阶低通（-3dB @8kHz、-6dB/倍频程），
     *        恒定滤波压制嘶嘶所在的高频段，且不会像过低的维纳增益底
     *        那样产生“音乐噪声”（沙沙）伪影。状态跨帧连续。
     */
    {
        float alpha = 1.0f - expf(-2.0f * (float)M_PI * ENH_HF_SHELF_FC_HZ / ENH_SAMPLE_RATE);
        for (int i = 0; i < ENH_FRAME_SIZE; i++) {
            s_shelf_state += alpha * (out_float[i] - s_shelf_state);
            out_float[i] = s_shelf_state;
        }
    }

    g_enh_dbg.beam_rms = calc_rms_local(out_float, ENH_FRAME_SIZE);

    /* ============ 7. 慢速 AGC + 峰值保护 ============ */
    float rms = g_enh_dbg.beam_rms;

    /**
     * @brief 只有声音够大时才更新增益，静音帧保持当前增益，
     *        避免把残留底噪越放越大。
     */
    if (rms > ENH_AGC_UPDATE_RMS) {
        float desired = ENH_AGC_TARGET_RMS / rms;
        if (desired < ENH_AGC_GAIN_MIN) desired = ENH_AGC_GAIN_MIN;
        if (desired > ENH_AGC_GAIN_MAX) desired = ENH_AGC_GAIN_MAX;
        s_agc_gain += ENH_AGC_EMA * (desired - s_agc_gain);
    }

    /** @brief 先求增益后峰值，超限整帧等比压回，保证不削顶。 */
    float peak = 0.0f;
    for (int i = 0; i < ENH_FRAME_SIZE; i++) {
        float v = fabsf(out_float[i] * s_agc_gain);
        if (v > peak) peak = v;
    }
    float limiter = (peak > ENH_PEAK_LIMIT) ? (ENH_PEAK_LIMIT / peak) : 1.0f;

    for (int i = 0; i < ENH_FRAME_SIZE; i++) {
        float v = out_float[i] * s_agc_gain * limiter;
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        out[i] = (int16_t)lrintf(v * 32767.0f);
    }

    g_enh_dbg.agc_gain = s_agc_gain;

    return ENH_FRAME_SIZE;
}
/***************************************************************END OF FILE****/
