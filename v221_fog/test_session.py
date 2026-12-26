import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from torch.distributions import Bernoulli, Normal
from v22_fog import replay_checkpoint as cp
from v22_fog.config import FogConfig
from v22_fog.batch import stack_frames
from v22_fog.fog_env import FogEnv
from .session import Session
from .policy import likelihood, distributions
from .opportunity import Opportunity
from .verify import equal

CFG = FogConfig("bilinear")


class TestSession(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_gradient_mask(self):
        z=torch.tensor([.7,-.4,.2],requires_grad=True)
        move=Normal(torch.zeros(3,2),torch.ones(3,2))
        bits=Bernoulli(logits=z)
        packed=torch.tensor([[0.,0.,1.,0.],[0.,0.,0.,1.],[0.,0.,1.,1.]])
        lp,h=likelihood(move,bits,packed)
        self.assertEqual(lp[0],move.log_prob(packed[:,:2])[0].sum())
        self.assertEqual(h[0],move.entropy()[0].sum())
        (lp+.01*h).sum().backward()
        self.assertEqual(z.grad[0],0)
        self.assertLess(z.grad[1],0)
        self.assertGreater(z.grad[2],0)

    def test_issue_and_effect(self):
        for mode in ("always","skip","learned"):
            s=Session(CFG,lanes=1,mode=mode)
            p=s.batch.envs[0].poll
            p.distance_m=99.99999
            p.query_rem_s=0.
            p.q_start=None
            _,_,ev=s.tick()
            self.assertTrue(ev["opportunity"].item())
            self.assertEqual(ev["action"][0,3].item(),int(mode=="learned"))
            if mode!="learned":
                self.assertEqual(p.used,mode=="always")
            v,c,packed,lp,*_=s.learner.pending[-1]
            recomputed,_=likelihood(*distributions(s.learner.actor,v,c),packed)
            self.assertTrue(torch.equal(recomputed,lp))

    def test_deterministic(self):
        s=Session(CFG,lanes=1)
        env=FogEnv(CFG,split="dev")
        frame=stack_frames([env.reset(seed=23000)[0]])
        torch_state=torch.get_rng_state()
        rng=s.learner.bit_rng.get_state()
        for b,choice in [(0.,True),(-2.,False),(2.,True)]:
            with torch.no_grad():
                s.learner.actor.query.bias.fill_(b)
            a=s.learner.decide(frame,deterministic=True)
            self.assertEqual(a[1].item(),choice)
            equal(a,s.learner.decide(frame,deterministic=True))
        equal(torch_state,torch.get_rng_state())
        equal(rng,s.learner.bit_rng.get_state())

    def test_rotation(self):
        with TemporaryDirectory() as tmp:
            s=Session(CFG,lanes=1)
            s.tick()
            s.save(tmp)
            s.tick()
            s.save(tmp)
            with self.assertRaises(cp.Incompatible):
                Session(CFG,lanes=1,mode="skip").resume(tmp)
            Path(tmp,"resume.pt").write_bytes(b"damaged")
            t=Session(CFG,lanes=1)
            self.assertEqual(t.resume(tmp),"previous.pt")
            self.assertEqual(t.steps,1)
            Path(tmp,"previous.pt").write_bytes(b"damaged")
            with self.assertRaises(cp.Corrupt):
                Session(CFG,lanes=1).resume(tmp)

    def test_bad_state(self):
        s=Session(CFG,lanes=1)
        state=s.batch.snapshot()
        state["lanes"][0]["poll"]["skipped"]=2
        with self.assertRaises(ValueError):
            s.batch.restore(state)
        state["lanes"][0]["poll"].pop("used")
        with self.assertRaises(ValueError):
            s.batch.restore(state)
        s.batch.envs[0].poll=Opportunity(pending=False)
        with self.assertRaises(ValueError):
            s.snapshot()

    def test_episode_boundary(self):
        s=Session(CFG,lanes=1)
        e=s.batch.envs[0]
        seed=e.map_seed
        e.steps=CFG.horizon-1
        s.batch.frame=stack_frames([e._frame(e.visible())])
        _,episodes,_=s.tick()
        self.assertEqual(len(episodes),1)
        self.assertNotEqual(e.map_seed,seed)
        self.assertIsInstance(e.poll,Opportunity)
        self.assertEqual((e.poll.opportunities,e.poll.query_rem_s),(0,.5))
        s.tick()

    def test_skip_handshake_restore(self):
        with TemporaryDirectory() as tmp:
            s=Session(CFG,lanes=1,mode="skip")
            for _ in range(100):
                s.tick()
                if s.batch.envs[0].poll.used is False:
                    break
            p=s.batch.envs[0].poll
            self.assertGreater(p.skipped,0)
            s.save(tmp)
            expected=s.tick()
            t=Session(CFG,lanes=1,mode="skip")
            t.resume(tmp)
            self.assertIs(t.batch.envs[0].poll.used,False)
            equal(expected,t.tick())
