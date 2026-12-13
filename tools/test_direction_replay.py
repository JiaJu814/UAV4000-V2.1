import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from uav92.direction_replay import DirectionBalancedReplay


def state(i,direction):
    s=np.zeros(66,dtype=np.float32);s[0]=i;s[64:]=direction;return s


class Tests(unittest.TestCase):
    def test_wrap_and_records_are_preserved(self):
        b=DirectionBalancedReplay(37,42)
        for i in range(200):
            s=state(i,(-1,i%3-1));b.add(s,i%4,float(i),s+np.r_[np.zeros(63),1,0,0],i%2==0,False)
        indexes=sum(b.groups,[]);self.assertEqual(sorted(indexes),list(range(37)))
        for g,members in enumerate(b.groups):
            for slot,index in enumerate(members):
                self.assertEqual(b.group_slot[index],slot);self.assertEqual(b.group_id[index],g)
        s,a,r,ns,t,tr=b.sample(37)
        self.assertEqual(len(set(s[:,0])),37);self.assertEqual(set(s[:,0]),set(range(163,200)))
        np.testing.assert_array_equal(r,s[:,0]);np.testing.assert_array_equal(a,s[:,0].astype(int)%4)
        np.testing.assert_array_equal(t,s[:,0].astype(int)%2==0)
        np.testing.assert_array_equal(ns[:,63],s[:,63]+1)

    def test_balance_without_duplicate_and_small_group(self):
        b=DirectionBalancedReplay(1000,42)
        for i in range(800):b.add(state(i,(-1,0) if i<80 else (1,1)),0,0,state(i,(0,1)),False,False)
        s,*_=b.sample(128)
        self.assertEqual(int((s[:,64]==-1).sum()),64);self.assertEqual(len(set(s[:,0])),128)
        c=DirectionBalancedReplay(1000,42)
        for i in range(800):c.add(state(i,(-1,0) if i<3 else (1,1)),0,0,state(i,(0,1)),False,False)
        s,*_=c.sample(128)
        self.assertEqual(int((s[:,64]==-1).sum()),3);self.assertEqual(len(set(s[:,0])),128)

    def test_seed_determinism_and_validation(self):
        a=DirectionBalancedReplay(1000,43);b=DirectionBalancedReplay(1000,43)
        for i in range(400):
            for replay in (a,b):replay.add(state(i,(i%3-1,(i//3)%3-1)),1,2,state(i,(0,1)),False,False)
        for x,y in zip(a.sample(256),b.sample(256)):np.testing.assert_array_equal(x,y)
        self.assertEqual(sum(row['sampled_count'] for row in a.stats()),256)
        with self.assertRaises(ValueError):a.add(np.zeros(64),0,0,np.zeros(64),False,False)


if __name__=='__main__':unittest.main()
