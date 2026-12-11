"""Persist aligned direction tracks from the on-time acoustic output."""
from collections import deque
import wave


class DirectionTracks:
    def __init__(self, folder, start, rate, encode, angle_distance, storage=None, slots=2):
        self.folder = folder
        self.start = self.cursor = start
        self.rate = rate
        self.encode = encode
        self.angle_distance = angle_distance
        self.storage = storage
        self.paths = [folder / f'direction_{slot}_full.wav' for slot in range(1, slots + 1)]
        self.pending_paths = [p.with_suffix('.wav.tmp') for p in self.paths]
        self.handles = []
        self.buffers = [bytearray() for _ in self.paths]
        self.zeros = bytes(2 * rate)
        self.track_ids = [None] * slots
        self.angles = [None] * slots
        self.usable_slots = 0 if slots == 3 else slots
        self.missing = deque()

    def mark_gap(self, start, end):
        self.missing.append((start, end))

    def _open(self):
        if self.handles:
            return
        if self.storage:
            owner = 'direction_tracks:' + self.storage.session_key(self.folder)
            self.storage.register(owner, self.folder, 'continuous', self.paths + self.pending_paths, active=True)
        try:
            for path in self.pending_paths:
                w = wave.open(str(path), 'wb')
                self.handles.append(w)
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(self.rate)
        except BaseException:
            for w in self.handles:
                w.close()
            raise

    def _flush(self):
        for handle, buffer in zip(self.handles, self.buffers):
            handle.writeframesraw(buffer)
            buffer.clear()

    def advance(self, end):
        if end<=self.cursor:
            return
        self._open()
        while end>self.cursor:
            count=min(end-self.cursor,self.rate)
            self._append([self.zeros[:count*2]] * len(self.paths), count)

    def _append(self, data, count):
        for buffer, audio in zip(self.buffers, data):
            buffer.extend(audio)
        self.cursor+=count
        if len(self.buffers[0])>=self.rate:
            self._flush()

    def _assign(self, outputs):
        visible={item[0]:item for item in outputs}
        self.usable_slots = max(self.usable_slots, len(outputs))
        assigned=[visible.pop(key,None) for key in self.track_ids]
        free=[i for i, item in enumerate(assigned[:self.usable_slots]) if item is None]
        for item in visible.values():
            angle=item[2]['direction_deg']
            nearest = lambda i:self.angle_distance(angle,self.angles[i]) if self.angles[i] is not None else 180
            slot = min(free, key=nearest)
            if len(self.paths) > 2 and nearest(slot) >= 30:
                slot = next((i for i in free if self.angles[i] is None), slot)
            assigned[slot]=item;free.remove(slot)
        for slot,item in enumerate(assigned):
            if item is not None:
                self.track_ids[slot]=item[0]
                self.angles[slot]=item[2]['direction_deg']
        return assigned

    def feed(self, outputs, through=None):
        if outputs:
            sample=outputs[0][2]['sample']
            count=len(outputs[0][1])
            if sample<self.cursor or len(outputs)>len(self.paths) or any(
                    m['sample']!=sample or len(y)!=count for _,y,m in outputs):
                raise ValueError('Unexpected real-time direction track sample order')
            self.advance(sample)
            self._open()
            while self.missing and self.missing[0][1]<=sample:
                self.missing.popleft()
            gap=bool(self.missing and self.missing[0][0]<sample+count)
            silence=self.zeros[:count*2]
            assigned=self._assign(outputs)
            data=[silence if gap or row is None else self.encode(row[1]) for row in assigned]
            self._append(data,count)
        if through is not None:self.advance(through)

    def close(self, end):
        try:
            self.advance(end)
            if self.cursor!=end:
                raise ValueError('Direction track length differs from capture clock')
            self._flush()
        finally:
            for handle in self.handles:
                handle.close()
        if self.handles:
            for pending, path, track_id in zip(self.pending_paths, self.paths, self.track_ids):
                if len(self.paths) == 2 or track_id is not None:
                    pending.replace(path)
                else:
                    pending.unlink(missing_ok=True)
