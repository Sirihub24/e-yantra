"""
Per-ore tracking in base_link (no ROS imports).

Ores do not move during a Task 4A run, so each detection is matched to the
nearest track in 3D and the published value is the MEDIAN of the last N
positions. Each track is held after it is confirmed, so its transform keeps
being published when a frame misses the ore.
"""

from collections import deque

import numpy as np


class Track:
    def __init__(self, pos, window):
        self.history = deque([np.asarray(pos, float)], maxlen=window)
        self.hits = 1
        self.misses = 0

    @property
    def position(self):
        return np.median(np.stack(self.history), axis=0)

    def add(self, pos):
        self.history.append(np.asarray(pos, float))
        self.hits += 1
        self.misses = 0


class OreTracker:
    """
    Tracks for ONE ore type.

    - gate_m:      a detection within this distance of a track updates it
    - min_hits:    hits needed before a track is published
    - max_tracks:  extra candidates allowed, so a false blob (tape, cable)
                   cannot push out a real ore; only the 2 best are published
    - drop_after:  unconfirmed tracks are deleted after this many missed frames
    """

    def __init__(self, window=30, gate_m=0.04, min_hits=8,
                 max_tracks=5, drop_after=40):
        self.window = window
        self.gate = gate_m
        self.min_hits = min_hits
        self.max_tracks = max_tracks
        self.drop_after = drop_after
        self.tracks = []
        self._locked = None      # [track_for_1, track_for_2] once fixed

    def update(self, detections):
        """detections: list of (x, y, z) in base_link for this frame."""
        used = set()
        # Greedy nearest-neighbour matching, closest pairs first
        pairs = []
        for di, d in enumerate(detections):
            for ti, t in enumerate(self.tracks):
                dist = np.linalg.norm(np.asarray(d) - t.position)
                if dist < self.gate:
                    pairs.append((dist, di, ti))
        pairs.sort()
        matched_t = set()
        for _, di, ti in pairs:
            if di in used or ti in matched_t:
                continue
            self.tracks[ti].add(detections[di])
            used.add(di)
            matched_t.add(ti)

        for ti, t in enumerate(self.tracks):
            if ti not in matched_t:
                t.misses += 1

        for di, d in enumerate(detections):
            if di not in used and len(self.tracks) < self.max_tracks:
                self.tracks.append(Track(d, self.window))

        # Remove unconfirmed tracks that keep missing (noise, glare)
        keep = []
        for t in self.tracks:
            if t.hits < self.min_hits and t.misses > self.drop_after:
                continue
            keep.append(t)
        self.tracks = keep
        if self._locked and any(t not in self.tracks for t in self._locked):
            self._locked = None

    def published(self):
        """
        Return {1: (x,y,z), 2: (x,y,z)} for confirmed ores.

        Naming rule: once two ores are confirmed, _1 is the one with the
        smaller y in base_link (x breaks ties). That order is then
        locked, so the names never swap mid-run.
        """
        confirmed = [t for t in self.tracks if t.hits >= self.min_hits]
        if not confirmed:
            return {}
        best = sorted(confirmed, key=lambda t: t.hits, reverse=True)[:2]

        if len(best) == 2:
            if self._locked is None or set(map(id, self._locked)) != set(map(id, best)):
                a, b = best
                pa, pb = a.position, b.position
                if abs(pa[1] - pb[1]) > 0.01:
                    first_a = pa[1] < pb[1]
                else:
                    first_a = pa[0] < pb[0]
                self._locked = [a, b] if first_a else [b, a]
            return {1: tuple(self._locked[0].position),
                    2: tuple(self._locked[1].position)}

        return {1: tuple(best[0].position)}
