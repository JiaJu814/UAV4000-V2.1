"""Opt-in direction-stratified replay; all samples are actual transitions."""
import numpy as np
from .agents.replay import Replay


class DirectionBalancedReplay(Replay):
    """Allocate each minibatch evenly across observed current-goal directions.

    Sample without replacement. If a group has fewer records than its share,
    redistribute unused slots among groups with remaining records. Neither the
    buffer contents nor rewards/TD targets are modified. No validation data,
    synthetic transitions, direction labels or expert actions are injected.
    """
    def __init__(self,capacity,seed):
        super().__init__(capacity,seed)
        self.groups=[[] for _ in range(9)]
        self.group_id=np.full(capacity,-1,dtype=np.int8)
        self.group_slot=np.zeros(capacity,dtype=np.int32)
        self.sample_counts=np.zeros(9,dtype=np.int64)

    def add(self,s,a,r,ns,terminated,truncated):
        direction=np.asarray(s)[64:66]
        if direction.shape!=(2,) or not np.isin(direction,(-1,0,1)).all():
            raise ValueError('direction replay requires the explicit 66D sign state')
        dx,dy=direction.astype(int);group=int((dx+1)*3+dy+1);index=self.pos
        old=int(self.group_id[index])
        if old>=0:
            members=self.groups[old];slot=int(self.group_slot[index]);last=members.pop()
            if slot<len(members):members[slot]=last;self.group_slot[last]=slot
        super().add(s,a,r,ns,terminated,truncated)
        self.group_id[index]=group;self.group_slot[index]=len(self.groups[group])
        self.groups[group].append(index)

    def sample(self,n):
        if n<=0 or n>self.size:raise ValueError('invalid minibatch size')
        active=[g for g in range(9) if self.groups[g]]
        quota={g:min(n//len(active),len(self.groups[g])) for g in active}
        remaining=n-sum(quota.values())
        while remaining:
            available=[g for g in active if quota[g]<len(self.groups[g])]
            for g in self.rng.permutation(available):
                quota[g]+=1;remaining-=1
                if not remaining:break
        selected=[]
        for g,count in quota.items():
            if count:
                selected.extend(self.rng.choice(self.groups[g],size=count,replace=False))
                self.sample_counts[g]+=count
        selected=np.asarray(selected,dtype=np.int64)
        self.rng.shuffle(selected)
        items=[self.buf[i] for i in selected]
        s,a,r,ns,t,tr=zip(*items)
        return np.stack(s),np.array(a),np.array(r),np.stack(ns),np.array(t),np.array(tr)

    def stats(self):
        return [dict(direction=[g//3-1,g%3-1],buffer_count=len(self.groups[g]),
                     sampled_count=int(self.sample_counts[g])) for g in range(9)]
