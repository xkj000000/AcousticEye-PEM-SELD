from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from monitor import Detector
from models.robust_aircompressor import CLASSES, SAMPLES


class RobustAirCompressorTests(unittest.TestCase):
    def test_only_a_clear_single_condition_becomes_a_candidate(self):
        detector = Detector("AirCompressor", "RobustAirCompressor")
        audio = .1*np.sin(np.arange(SAMPLES)*.1).astype(np.float32)
        with patch("models.robust_aircompressor.preprocess.load_audio", return_value=(audio,16000)):
            scores = np.zeros((1,len(CLASSES)))
            scores[0, CLASSES.index("Bearing")] = .92
            scores[0, CLASSES.index("LOV")] = .08
            with patch.object(detector.robust, "scores", return_value=scores):
                verdict = detector.classify(Path("not-read.wav"))
                self.assertEqual(verdict["label"], "Bearing")
                self.assertTrue(verdict["is_fault"])
            scores[0, CLASSES.index("Bearing")] = .51
            scores[0, CLASSES.index("LOV")] = .49
            with patch.object(detector.robust, "scores", return_value=scores):
                verdict = detector.classify(Path("not-read.wav"))
                self.assertEqual(verdict["label"], "unknown")
                self.assertEqual(verdict["details"]["decision"], "abstained")
