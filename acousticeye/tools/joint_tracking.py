"""Track angular motion using timestamped, current sound evidence."""
from collections import deque
import math

FS = 48000
ANGLE_GATE = 22
STABLE_SPREAD = 14
MIN_OBSERVATIONS = 3
MAX_VELOCITY = 240.


def distance(first, second):
    return abs((first-second+180) % 360-180)


def difference(first, second):
    return (first-second+180) % 360-180


class DirectionTracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.last_sample = -1

    def update(self, rows, sample):
        if sample <= self.last_sample:
            for row in rows:
                row.update(direction_confirmed=False, location_valid=False)
            return rows
        self.last_sample = sample
        self.tracks = {key:track for key,track in self.tracks.items() if sample-track['sample']<=2.2*FS}
        measured = {}
        for index,row in enumerate(rows):
            stamp = row.get('direction_sample', sample)
            if type(stamp) is not int or stamp>sample or sample-stamp>.65*FS:
                row.update(direction_confirmed=False, location_valid=False)
                continue
            measured[index] = stamp
        pairs = []
        for index,stamp in measured.items():
            row = rows[index]
            for key,track in self.tracks.items():
                if track.get('label') != row.get('label') or stamp<track['sample']:
                    continue
                dt = (stamp-track['sample'])/FS
                predicted = (track['angle']+track['velocity']*dt)%360
                error = distance(row['angle'], predicted)
                gate = ANGLE_GATE+min(35., MAX_VELOCITY*dt*.5)
                if error<=gate:
                    pairs.append((error,key,index))
        assigned,used = {},set()
        for error,key,index in sorted(pairs):
            if index not in assigned and key not in used:
                assigned[index]=key
                used.add(key)
        for index,stamp in measured.items():
            row=rows[index]
            raw=row['angle']
            key=assigned.get(index)
            if key is None:
                key=self.next_id
                self.next_id+=1
                self.tracks[key]=dict(angle=raw,velocity=0.,sample=stamp,
                    label=row.get('label'),history=deque(maxlen=4),last_raw=raw,unwrapped=float(raw))
            track=self.tracks[key]
            if track['history'] and stamp==track['sample']:
                # Reusing one acoustic observation must not count as confirmation.
                current=(track['angle']+track.get('prediction_velocity',track['velocity'])*(sample-stamp)/FS)%360
                row.update(raw_angle=raw,angle=round(current)%360,track_id=key,
                    direction_confirmed=track.get('confirmed',False),
                    angular_velocity_deg_s=round(track['velocity'],2),direction_sample=stamp,
                    direction_prediction_seconds=round((sample-stamp)/FS,3),
                    location_valid=track.get('confirmed',False) and row.get('location_valid',True))
                continue
            unwrapped=track['unwrapped']+difference(raw,track['last_raw'])
            history=track['history']
            history.append((stamp,unwrapped))
            times=[(point[0]-stamp)/FS for point in history]
            values=[point[1] for point in history]
            mean_t=sum(times)/len(times);mean_y=sum(values)/len(values)
            denominator=sum((t-mean_t)**2 for t in times)
            velocity=(sum((t-mean_t)*(y-mean_y) for t,y in zip(times,values))/denominator
                      if denominator>1e-9 else 0.)
            fit=mean_y-velocity*mean_t
            residual=max(abs(y-(fit+velocity*t)) for t,y in zip(times,values))
            stable=len(history)>=MIN_OBSERVATIONS and residual<=STABLE_SPREAD and abs(velocity)<=MAX_VELOCITY
            velocity=max(-MAX_VELOCITY,min(MAX_VELOCITY,velocity))
            angle=(unwrapped*.8+fit*.2)%360
            recent_velocity=(values[-1]-values[-2])/(times[-1]-times[-2]) if len(times)>1 and times[-1]>times[-2] else velocity
            # A newly observed reversal invalidates extrapolation along the old
            # trend; retain the current measured position until the fit catches up.
            prediction_velocity=0. if recent_velocity*velocity<0 and abs(recent_velocity-velocity)>30 else velocity
            track.update(angle=angle,velocity=velocity,sample=stamp,last_raw=raw,unwrapped=unwrapped,
                         confirmed=stable,prediction_velocity=prediction_velocity)
            # Predict only from fresh acoustic evidence, never through a missing result.
            current=(angle+prediction_velocity*(sample-stamp)/FS)%360
            row.update(raw_angle=raw,angle=round(current)%360,track_id=key,direction_confirmed=stable,
                       angular_velocity_deg_s=round(velocity,2),direction_sample=stamp,
                       direction_prediction_seconds=round((sample-stamp)/FS,3),
                       location_valid=stable and row.get('location_valid',True))
        return rows
