from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "acousticeye/tools"))
from site_calibration import Confirmation, FEATURES, Profile, SCHEMA


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        profile = Profile(dict(schema=SCHEMA, sources=2, labels=["normal", "Bearing"],
                               center=[0] * FEATURES, scale=[1] * FEATURES,
                               prototypes=[[0] * FEATURES, [2] * FEATURES], radii=[1, 1]))
        self.confirmation = Confirmation(profile)
        self.request = dict(session_id="room", source_id=1, native_source_ids=[17],
                            direction_valid=True, direction_deg=270, active_fraction=1)

    def check_window(self, seconds, **changes):
        request = dict(self.request, start_sample=seconds * 48000, end_sample=(seconds + 2) * 48000)
        request.update(changes)
        with patch("site_calibration.signatures", return_value=np.full((1, FEATURES), 2)):
            return self.confirmation.evaluate(request, Path("unused.wav"))

    def test_overlapping_windows_wait_for_six_seconds_of_distinct_audio(self):
        for seconds in range(4):
            result, detail = self.check_window(seconds)
            self.assertIsNone(result)
            self.assertEqual(detail["nonoverlapping_windows"], 1 + seconds//2)
        result, detail = self.check_window(4)
        self.assertEqual(result["label"], "Bearing")
        self.assertEqual(detail["nonoverlapping_windows"], 3)

    def test_unconfirmed_direction_and_changed_identity_clear_previous_evidence(self):
        for seconds in (0, 2, 4):
            self.check_window(seconds)
        self.assertEqual(self.check_window(6, direction_valid=False)[1]["state"],
                         "audio_or_direction_unconfirmed")
        self.assertIsNone(self.check_window(7)[0])
        self.assertIsNone(self.check_window(9)[0])
        result, detail = self.check_window(11, native_source_ids=[18])
        self.assertIsNone(result)
        self.assertEqual(detail["nonoverlapping_windows"], 1)

    def test_unknown_spectral_signature_abstains(self):
        profile = self.confirmation.profile
        self.assertIsNone(profile.predict(np.ones(FEATURES)))
        self.assertIsNone(profile.predict(np.full(FEATURES, 20)))

    def test_calibration_clears_confirmation_on_raw_reference_input(self):
        for seconds in (0, 2):
            self.check_window(seconds)
        result, detail = self.check_window(4, model_input="raw_reference_mic_1")
        self.assertIsNone(result)
        self.assertEqual(detail["state"], "site_reference_input_mismatch")
        result, detail = self.check_window(6, model_input="enhanced_source")
        self.assertIsNone(result)
        self.assertEqual(detail["nonoverlapping_windows"], 1)

    def test_hybrid_calibration_uses_only_hybrid_audio(self):
        profile = Profile(dict(schema=SCHEMA, sources=3, separation="hybrid", labels=["normal", "Bearing"],
                               center=[0] * FEATURES, scale=[1] * FEATURES,
                               prototypes=[[0] * FEATURES, [2] * FEATURES], radii=[1, 1]))
        self.confirmation = Confirmation(profile)
        self.assertEqual(self.check_window(0)[1]["state"], "site_reference_input_mismatch")
        for seconds in (0, 2, 4):
            result, _ = self.check_window(seconds, model_input="hybrid_enhanced_source")
        self.assertEqual(result["label"], "Bearing")

    def test_directional_calibration_requires_matching_beam_input(self):
        self.confirmation.profile.separation = "directional"
        self.assertEqual(self.check_window(0)[1]["state"], "site_reference_input_mismatch")
        for seconds in (0, 2, 4):
            result, _ = self.check_window(seconds, model_input="directional_beam")
        self.assertEqual(result["label"], "Bearing")


if __name__ == "__main__":
    unittest.main()
