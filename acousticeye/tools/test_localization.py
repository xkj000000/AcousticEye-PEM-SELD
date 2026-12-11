"""GCC-PHAT mathematical regression (stdlib only; no device required).

Reads numeric parameters from the firmware. This is a reference model, not an
execution of the ESP32 FFT kernel. Run: python tools/test_localization.py
"""

import cmath
import math
from pathlib import Path
import random
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "components/calc/calc_direction.c").read_text(encoding="utf-8")
HEADER = (ROOT / "components/calc/calc_direction.h").read_text(encoding="utf-8")


def parameter(name):
    match = re.search(r"^#define\s+" + name + r"\s+([\d.]+)f?\s*$", SOURCE, re.M)
    if not match:
        raise ValueError(f"Not a numeric firmware parameter: {name}")
    return float(match[1])


FS = parameter("SSL_SAMPLE_RATE")
DISTANCE = parameter("SSL_MIC_DISTANCE_M")
SPEED = parameter("SSL_SOUND_VELOCITY")
MAX_DELAY = FS * DISTANCE / SPEED
N = int(re.search(r"^#define\s+PDM_SAMPLE_SIZE\s+(\d+)", HEADER, re.M).group(1))


def firmware_offset():
    expression = re.search(r"^#define\s+SSL_MAX_OFFSET\s+(.+)$", SOURCE, re.M).group(1).strip()
    if expression.isdigit():
        return int(expression)
    if expression == "((int)(SSL_MAX_DELAY_S * SSL_SAMPLE_RATE) + 2)":
        return int(MAX_DELAY) + 2
    raise ValueError(f"Update the reference for the new search expression: {expression}")


OFFSET = firmware_offset()


def fft(values, inverse=False):
    n = len(values)
    if n == 1:
        return list(values)
    even = fft(values[::2], inverse)
    odd = fft(values[1::2], inverse)
    sign = 1 if inverse else -1
    twiddles = [cmath.exp(sign * 2j * math.pi * k / n) * odd[k] for k in range(n // 2)]
    return ([a + b for a, b in zip(even, twiddles)] +
            [a - b for a, b in zip(even, twiddles)])


def preprocess(values):
    mean = sum(values) / len(values)
    return [(v - mean) * (0.5 - 0.5 * math.cos(2 * math.pi * i / N))
            for i, v in enumerate(values)]


def gcc_delay(a, b, offset, mirror=True):
    fa, fb = fft(preprocess(a)), fft(preprocess(b))
    cross = []
    for k, (av, bv) in enumerate(zip(fa, fb)):
        hz = min(k, N - k) * FS / N
        v = bv * av.conjugate()
        cross.append(v / max(abs(v), 1e-10)
                     if parameter("GCC_MIN_FREQ_HZ") <= hz <= parameter("GCC_MAX_FREQ_HZ") else 0j)
    if mirror:
        for k in range(1, N // 2):
            cross[N - k] = cross[k].conjugate()
    corr = [v.real / N for v in fft(cross, inverse=True)]
    search = [corr[lag % N] for lag in range(-offset, offset + 1)]
    peak_i = max(range(len(search)), key=search.__getitem__)
    peak = search[peak_i]
    guard = int(parameter("PEAK_RATIO_GUARD_BINS"))
    second = max([1e-6] + [v for i, v in enumerate(search) if abs(i - peak_i) > guard])
    delay = peak_i - offset
    if 0 < peak_i < len(search) - 1:
        y0, y1, y2 = search[peak_i - 1:peak_i + 2]
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-10:
            delay += (y0 - y2) / (2 * denom)
    return delay, peak, peak / second


def plane_wave(angle, seed=1234, dc=0.0):
    """Continuous, broadband source evaluated at each mic's arrival time."""
    rng = random.Random(seed)
    tones = [(rng.uniform(550, 3100), rng.uniform(-math.pi, math.pi)) for _ in range(40)]
    rad = math.radians(angle)
    dx, dy = MAX_DELAY * math.cos(rad), MAX_DELAY * math.sin(rad)
    arrivals = (-dx / 2, dx / 2, -dy / 2, dy / 2)
    return [[dc + sum(0.007 * math.sin(2 * math.pi * hz * (n - t) / FS + phase)
                      for hz, phase in tones) for n in range(N)] for t in arrivals]


def estimate(frame, offset):
    x = gcc_delay(frame[0], frame[1], offset)
    y = gcc_delay(frame[2], frame[3], offset)
    angle = math.degrees(math.atan2(y[0], x[0])) % 360
    return angle, x, y


def angle_error(a, b):
    return abs((a - b + 180) % 360 - 180)


class LocalizationReferenceTests(unittest.TestCase):
    def test_delay_sign_and_fractional_samples(self):
        for angle in (30, 135, 225, 300):
            with self.subTest(angle=angle):
                _, x, y = estimate(plane_wave(angle), OFFSET)
                self.assertLess(abs(x[0] - MAX_DELAY * math.cos(math.radians(angle))), 0.35)
                self.assertLess(abs(y[0] - MAX_DELAY * math.sin(math.radians(angle))), 0.35)

    def test_cardinals_have_an_interpolatable_peak(self):
        # The old +/-7 search rejects these as clipped (abs(delay) >= 6.75).
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle):
                frame = plane_wave(angle)
                _, old_x, old_y = estimate(frame, 7)
                self.assertGreaterEqual(max(abs(old_x[0]), abs(old_y[0])), 6.75)
                actual, x, y = estimate(frame, OFFSET)
                self.assertGreater(OFFSET, math.ceil(MAX_DELAY))
                self.assertLess(angle_error(actual, angle), 2)
                self.assertLessEqual(max(abs(x[0]), abs(y[0])), MAX_DELAY)
                self.assertGreaterEqual(min(x[1], y[1]), parameter("MIN_PEAK_VALUE_GCC"))
                self.assertGreaterEqual(min(x[2], y[2]), parameter("MIN_PEAK_RATIO_GCC"))

    def test_full_circle(self):
        errors = []
        for angle in range(0, 360, 10):
            for seed in (1234, 4321, 9876):
                actual, x, y = estimate(plane_wave(angle, seed), OFFSET)
                self.assertLessEqual(max(abs(x[0]), abs(y[0])), MAX_DELAY)
                self.assertGreaterEqual(min(x[2], y[2]), parameter("MIN_PEAK_RATIO_GCC"))
                errors.append(angle_error(actual, angle))
        self.assertLess(max(errors), 4)
        print(f"\n108 synthetic directions: mean error={sum(errors)/len(errors):.3f} deg, "
              f"max error={max(errors):.3f} deg (reference model)")

    def test_dc_offset_does_not_change_direction(self):
        a, _, _ = estimate(plane_wave(42), OFFSET)
        b, _, _ = estimate(plane_wave(42, dc=0.25), OFFSET)
        self.assertLess(angle_error(a, b), 1e-8)

    def test_out_of_geometry_delay(self):
        # Delays beyond 5 cm must remain invalid even with a wider search.
        frame = plane_wave(0)
        delayed = [0.0] * 8 + frame[0][:-8]
        delay, _, _ = gcc_delay(frame[0], delayed, OFFSET)
        self.assertGreater(abs(delay), MAX_DELAY)

    def test_positive_spectrum_mirroring_preserves_result(self):
        # Independent channel noise also has Hermitian symmetry.
        rng = random.Random(7)
        frame = plane_wave(135)
        a = [v + rng.gauss(0, 0.002) for v in frame[0]]
        b = [v + rng.gauss(0, 0.002) for v in frame[1]]
        full = gcc_delay(a, b, OFFSET, mirror=False)
        mirrored = gcc_delay(a, b, OFFSET, mirror=True)
        for expected, actual in zip(full, mirrored):
            self.assertAlmostEqual(actual, expected, places=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
