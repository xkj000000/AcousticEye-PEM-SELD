"""Direction updates follow motion without accepting stale or repeated evidence."""
import unittest

from joint_tracking import DirectionTracker, FS, distance


def observation(angle, sample=None, label="bearing", valid=True):
    row = dict(angle=angle, label=label, location_valid=valid)
    if sample is not None:
        row["direction_sample"] = sample
    return row


class JointTrackingTests(unittest.TestCase):
    def test_motion_crosses_zero_and_compensates_measurement_age(self):
        tracker = DirectionTracker()
        identifiers = set()
        for index in range(20):
            now = round((1 + index * .2) * FS)
            measured = now - round(.3 * FS)
            row = observation((350 + 90 * measured / FS) % 360, measured)
            tracker.update([row], now)
            identifiers.add(row["track_id"])
            if index >= 2:
                self.assertTrue(row["location_valid"])
                self.assertLess(distance(row["angle"], (350 + 90 * now / FS) % 360), 1.1)
        self.assertEqual(len(identifiers), 1)

    def test_repeated_acoustic_measurement_does_not_confirm_a_track(self):
        tracker = DirectionTracker()
        stamp = FS
        for index in range(3):
            row = observation(40, stamp)
            tracker.update([row], stamp + index * FS // 5)
            self.assertFalse(row["direction_confirmed"])
        self.assertEqual(len(tracker.tracks), 1)
        self.assertEqual(len(next(iter(tracker.tracks.values()))["history"]), 1)

    def test_large_unexplained_jump_requires_new_confirmation(self):
        tracker = DirectionTracker()
        for index in range(3):
            row = observation(20)
            tracker.update([row], FS + index * FS // 5)
        self.assertTrue(row["location_valid"])
        previous = row["track_id"]
        row = observation(190)
        tracker.update([row], 2 * FS)
        self.assertNotEqual(row["track_id"], previous)
        self.assertFalse(row["location_valid"])

    def test_distinct_fault_labels_keep_identity_when_directions_cross(self):
        tracker = DirectionTracker()
        identifiers = {}
        for index in range(10):
            rows = [observation(40 + index * 4, label="bearing"),
                    observation(80 - index * 4, label="valve")]
            tracker.update(rows, FS + index * FS // 5)
            for row in rows:
                identifiers.setdefault(row["label"], row["track_id"])
                self.assertEqual(identifiers[row["label"]], row["track_id"])
        self.assertNotEqual(identifiers["bearing"], identifiers["valve"])

    def test_stale_future_and_out_of_order_evidence_is_rejected(self):
        for stamp in (0, 2 * FS):
            tracker = DirectionTracker()
            row = observation(60, stamp)
            tracker.update([row], FS)
            self.assertFalse(row["location_valid"])
            self.assertFalse(tracker.tracks)
        tracker = DirectionTracker()
        tracker.update([observation(60)], FS)
        row = observation(60)
        tracker.update([row], FS)
        self.assertFalse(row["location_valid"])

    def test_missing_results_do_not_create_predicted_fault_events(self):
        tracker = DirectionTracker()
        for index in range(3):
            tracker.update([observation(index * 5)], FS + index * FS // 5)
        self.assertEqual(tracker.update([], 2 * FS), [])
        row = observation(60)
        tracker.update([row], 4 * FS)
        self.assertFalse(row["location_valid"])

    def test_reversing_motion_limits_old_velocity_overshoot(self):
        import numpy as np
        tracker=DirectionTracker()
        errors=[]
        def position(t):
            phase=t%2.4
            return (350+90*(phase if phase<=1.2 else 2.4-phase))%360
        for index in range(60):
            now=1+index*.2
            stamp=round((now-.3)*FS)
            row=observation(position(now-.3),stamp)
            tracker.update([row],round(now*FS))
            if row['location_valid']:
                errors.append(distance(row['angle'],position(now)))
        self.assertGreaterEqual(len(errors),58)
        self.assertLessEqual(float(np.percentile(errors,95)),40)

    def test_spatial_rejection_is_never_promoted_by_motion_fit(self):
        tracker = DirectionTracker()
        for index in range(5):
            row = observation(60 + index * 2, valid=False)
            tracker.update([row], FS + index * FS // 5)
            self.assertFalse(row["location_valid"])


if __name__ == "__main__":
    unittest.main()
