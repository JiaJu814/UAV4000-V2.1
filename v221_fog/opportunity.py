"""Experimental D03 interface. Attach only after reset, before the first step."""
from dataclasses import dataclass
from typing import Optional
from v22_fog.polling import PollingState


@dataclass
class Opportunity(PollingState):
    pending: Optional[bool] = None
    opportunities: int = 0
    skipped: int = 0
    used: Optional[bool] = None

    def choose(self, ask):
        if type(ask) is not bool:
            raise TypeError("ask must be a boolean")
        if self.pending is not None:
            raise RuntimeError("one decision per control step")
        self.pending=ask

    def advance(self,times,path,lengths=None):
        if self.pending is None:
            raise RuntimeError("pre-step decision missing")
        ask,self.pending=self.pending,None
        self.used=None
        threshold=self.next_trigger_m
        window=super().advance(times,path,lengths)
        if self.next_trigger_m==threshold:
            return window  # no new decision, including a carried handshake
        self.opportunities+=1
        self.used=ask
        if ask:
            return window
        self.skipped+=1
        self.query_rem_s=0.
        self.q_start=None
        return None
