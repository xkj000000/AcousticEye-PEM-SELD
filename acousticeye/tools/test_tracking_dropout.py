"""Localization dropout handling must not turn silent leakage into a live source."""
import unittest
import numpy as np
from record_sources import SourceEngine,DirectionDisplay,FS,HOP
from test_sources import scene


class TrackingDropoutTests(unittest.TestCase):
    def test_continuing_independent_sound_bridges_missed_direction_peak(self):
        raw,_=scene([0,90],seconds=3.5)
        engine=SourceEngine(max_sources=2)
        # The second direction is missing for 2.5 s, but its real audio remains.
        clock=[0]
        engine.detect=lambda spectrum,level: [(0,1),(90,1)] if clock[0]<FS//2 else [(0,1)]
        latest=[]
        try:
            for index in range(0,len(raw),HOP):
                clock[0]=index;latest=engine.process(raw[index:index+HOP],index)
            self.assertEqual(engine.next_id,3)
            second=next(info for key,_,info in latest if key==2)
            self.assertTrue(second['active'])
            self.assertEqual(second['direction_status'],'held')
            self.assertGreater(second['direction_age_s'],2)
        finally:engine.close()

    def test_missing_direction_is_not_held_indefinitely(self):
        raw,_=scene([0,90],seconds=5)
        engine=SourceEngine(max_sources=2);clock=[0]
        engine.detect=lambda spectrum,level: [(0,1),(90,1)] if clock[0]<FS//2 else [(0,1)]
        try:
            for index in range(0,len(raw),HOP):
                clock[0]=index;engine.process(raw[index:index+HOP],index)
            self.assertNotIn(2,engine.tracks)
        finally:engine.close()

    def test_silent_missing_source_expires_on_original_timeout(self):
        two,_=scene([0,90],seconds=.5)
        one,_=scene([0],seconds=2.5)
        raw=np.concatenate((two,one));engine=SourceEngine(max_sources=2);clock=[0]
        engine.detect=lambda spectrum,level: [(0,1),(90,1)] if clock[0]<len(two) else [(0,1)]
        became_inactive=False
        try:
            for index in range(0,len(raw),HOP):
                clock[0]=index
                for key,_,info in engine.process(raw[index:index+HOP],index):
                    if key==2 and index>len(two)+FS//2 and not info['active']:became_inactive=True
            self.assertTrue(became_inactive)
            self.assertNotIn(2,engine.tracks)
        finally:engine.close()

    def test_initial_direction_bias_can_correct_without_new_id(self):
        raw,_=scene([0,120],seconds=.3)
        engine=SourceEngine(max_sources=2);clock=[0]
        engine.detect=lambda spectrum,level: [(0,1),(120 if clock[0]<HOP*4 else 158,1)]
        try:
            for index in range(0,len(raw),HOP):
                clock[0]=index;engine.process(raw[index:index+HOP],index)
            self.assertEqual(engine.next_id,3)
            self.assertGreater(engine.tracks[2]['angle'],150)
        finally:engine.close()


if __name__=='__main__':unittest.main()
