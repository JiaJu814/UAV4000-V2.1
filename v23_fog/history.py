"""Public telemetry only. No map, target locations or simulator references."""
from dataclasses import asdict, dataclass
from math import isfinite
import numpy as np

N, HISTORY = 20, 4


@dataclass(frozen=True, slots=True)
class Reply:
    node: int
    dbm: float
    demand_s: float


@dataclass(frozen=True, slots=True)
class Reading:
    time_s: float
    uav_x: float
    uav_y: float
    dbm: float


def check_number(x):
    if type(x) not in (float, int) or not isfinite(x):
        raise ValueError("expected finite scalar")


def check_id(i):
    if type(i) is not int or not 0 <= i < N:
        raise ValueError("invalid node ID")


def check_reading(r):
    for x in (r.time_s, r.uav_x, r.uav_y, r.dbm):
        check_number(x)
    if r.time_s < 0 or not (0 <= r.uav_x <= 4000 and 0 <= r.uav_y <= 4000):
        raise ValueError("invalid clock or own position")


class RadioHistory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = -1.
        self.demand = [None]*N
        self.history = [[] for _ in range(N)]

    def complete(self, time_s, own_xy, replies):
        """Commit an entire answered query, including valid empty responses."""
        x, y = own_xy
        check_reading(Reading(time_s, x, y, 0.))
        if time_s <= self.last:
            raise ValueError("out-of-order query")
        updates = {}
        for r in replies:
            if type(r) is not Reply:
                raise TypeError("only public replies")
            check_id(r.node)
            check_number(r.dbm)
            check_number(r.demand_s)
            if (r.node in updates or r.demand_s <= 0
                    or self.demand[r.node] not in (None, r.demand_s)):
                raise ValueError("duplicate or changed initial demand")
            updates[r.node] = r
        for i, r in updates.items():
            self.demand[i] = r.demand_s
            self.history[i] = (self.history[i]+[Reading(time_s,x,y,r.dbm)])[-HISTORY:]
        self.last = time_s

    def observe(self, now):
        check_number(now)
        if now < max(self.last, 0):
            raise ValueError("future observation")
        # Fixed public ID order. Old readings carry their age, never a new timestamp.
        values = np.zeros((N,HISTORY,5), dtype=np.float32)
        for i, row in enumerate(self.history):
            for j, r in enumerate(reversed(row)):
                values[i,j] = r.dbm, r.uav_x, r.uav_y, now-r.time_s, 1.
        demand = np.asarray([d or 0. for d in self.demand],dtype=np.float32)
        return values,demand

    def snapshot(self):
        return dict(schema="D04/history/1",last=self.last,demand=self.demand.copy(),
                    history=[[asdict(r) for r in row] for row in self.history])

    @classmethod
    def restore(cls, packet):
        if set(packet)!={"schema","last","demand","history"} or packet["schema"]!="D04/history/1":
            raise ValueError("unexpected schema")
        s=cls()
        s.last=packet["last"]
        check_number(s.last)
        if s.last<0 and s.last!=-1 or len(packet["history"])!=N or len(packet["demand"])!=N:
            raise ValueError("invalid state")
        at={}
        for i,(d,row) in enumerate(zip(packet["demand"],packet["history"])):
            if len(row)>HISTORY or bool(row)!=(d is not None):
                raise ValueError("inconsistent history")
            if d is not None:
                check_number(d)
                if d<=0:
                    raise ValueError("invalid demand")
            s.demand[i]=d
            prev=-1.
            for item in row:
                r=Reading(**item)
                check_reading(r)
                xy=(r.uav_x,r.uav_y)
                if not prev<r.time_s<=s.last or at.setdefault(r.time_s,xy)!=xy:
                    raise ValueError("inconsistent time or position")
                s.history[i].append(r)
                prev=r.time_s
        return s
