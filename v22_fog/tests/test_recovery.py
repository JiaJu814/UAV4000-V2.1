from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from v22_fog import FogConfig, Job, run_job
from v22_fog.batch import FlightBatch, Transition
from v22_fog.learners import PPO, SAC
from v22_fog.networks import weight_hash
from v22_fog import replay_checkpoint as cp

CFG = FogConfig("gaussian")


def frame(ids):
    return (torch.tensor(ids, dtype=torch.float32)[:, None].expand(-1, 85).clone(),
            torch.tensor(ids, dtype=torch.uint8)[:, None, None].expand(-1, 40, 40).clone())


def transition(ids):
    n = len(ids)
    done = torch.arange(n) == 0
    return Transition(frame(ids), torch.arange(n).float() + 1., done, done.clone(), [])


class RingTests(unittest.TestCase):
    def test_wraparound_owns_both_frames(self):
        ring = cp.Replay(42, 3)
        for start in (0, 2):
            ids = [start, start + 1]
            current = frame(ids)
            t = transition([i + 10 for i in ids])
            ring.add(current, t.next_frame, torch.zeros(2, 2), t.reward, t.done, t.truncated)
            current[1].fill_(99)
            t.next_frame[1].fill_(99)
        self.assertEqual((ring.pos, ring.size, ring.data.shape), (1, 3, (3, 175)))
        self.assertEqual(ring.cov_s[:, 0, 0].tolist(), [3, 1, 2])
        self.assertEqual(ring.cov_ns[:, 0, 0].tolist(), [13, 11, 12])
        self.assertEqual(ring.data[:, 173:].tolist(), [[0, 0], [0, 0], [1, 1]])
        other = cp.Replay(0, 3)
        other.restore(ring.snapshot())
        torch.testing.assert_close(other.sample(3), ring.sample(3))

    def test_real_terminal_committed_before_reset(self):
        batch = FlightBatch(CFG, 42, 2)
        batch.envs[0].steps = 599
        before = batch.envs[0].map_seed
        with patch("v22_fog.learners.Replay", return_value=cp.Replay(42, 4)):
            agent = SAC(CFG, 42, lanes=2)
        original = agent.replay.add

        def observe(*args):
            self.assertTrue(batch.envs[0].done)
            self.assertEqual(batch.envs[0].map_seed, before)
            original(*args)

        with patch.object(agent.replay, "add", side_effect=observe):
            _, rows = batch.tick(agent, 0)
        self.assertEqual(rows[0]["map_seed"], before)
        self.assertEqual(agent.replay.data[0, 85+74].item(), 0.)
        self.assertEqual(agent.replay.data[0, 173:].tolist(), [1, 1])
        self.assertTrue(agent.replay.cov_ns[0].any())
        self.assertFalse(batch.frame[1][0].any())
        self.assertEqual(batch.frame[0][0, 74].detach().cpu().item(), 1.)
        self.assertNotEqual(batch.envs[0].map_seed, before)
        self.assertEqual(batch.pool.global_ep_idx, 3)


class Recovery(unittest.TestCase):
    def test_runner_continuous_vs_split_before_first_update(self):
        job = Job(CFG, device="cpu", lanes=1, smoke=True)
        with TemporaryDirectory() as folder:
            direct, split = Path(folder) / "direct", Path(folder) / "split"
            run_job(job, direct, until=4)
            run_job(job, split, until=2)
            run_job(job, split, resume=True, until=4)
            a, b = [cp.restore(path, job.identity())[0] for path in (direct, split)]
            torch.testing.assert_close(a["learner"]["buffer"], b["learner"]["buffer"],
                                       atol=0, rtol=0)
            torch.testing.assert_close(a["rng"]["cpu"], b["rng"]["cpu"])
            self.assertEqual(a["flights"]["exposure"], b["flights"]["exposure"])
            self.assertEqual(a["validation"], [])
            self.assertFalse((split / "final.pt").exists())

    def test_runner_continuous_vs_split_across_first_update(self):
        job = Job(CFG, device="cpu", lanes=8, smoke=True)
        with TemporaryDirectory() as folder:
            direct, split = Path(folder) / "direct", Path(folder) / "split"
            reference = run_job(job, direct, until=2048)
            run_job(job, split, until=1000)
            res = run_job(job, split, resume=True, until=2048)
            self.assertEqual(res["updates"], 100)
            self.assertEqual(res["actor_sha256"], reference["actor_sha256"])
            self.assertEqual(res["training"], reference["training"])
            a, b = [cp.restore(path, job.identity())[0] for path in (direct, split)]
            torch.testing.assert_close(a["learner"]["buffer"], b["learner"]["buffer"],
                                       atol=0, rtol=0)
            torch.testing.assert_close(a["rng"]["cpu"], b["rng"]["cpu"])
            self.assertEqual(a["learner"]["rng"], b["learner"]["rng"])
            self.assertEqual(a["episodes"], b["episodes"])
            def losses(path):
                return [row["loss"] for log in sorted(path.glob("attempt-*.jsonl"))
                        for row in map(json.loads, log.read_text(encoding="utf8").splitlines())
                        if row["event"] == "update"]
            self.assertEqual(losses(direct), losses(split))
            self.assertEqual(len(losses(split)), 1)
            self.assertEqual(a["learner"]["updates"], 100)
            self.assertEqual(a["learner"]["updates"], b["learner"]["updates"])
            for k in ("actor", "critic"):
                for p1, p2 in zip(a["learner"]["parts"][k].values(),
                                  b["learner"]["parts"][k].values()):
                    torch.testing.assert_close(p1, p2, atol=0, rtol=0)
            self.assertEqual(a["flights"]["exposure"], b["flights"]["exposure"])

    def test_atomic_fallback_and_rejection(self):
        with TemporaryDirectory() as folder:
            identity = dict(config=CFG.to_json())
            for step in (10, 20):
                cp.save(folder, identity, dict(steps=step))
            path = Path(folder) / "resume.pt"
            outer = torch.load(path, weights_only=True, map_location="cpu")
            self.assertEqual(outer["zlib"].dtype, torch.uint8)
            self.assertEqual(cp.restore(folder, identity)[0]["steps"], 20)
            with self.assertRaises(cp.Incompatible):
                cp.restore(folder, dict(config=FogConfig("zero").to_json()))
            outer["zlib"][0] ^= 1
            torch.save(outer, path)
            self.assertEqual(cp.restore(folder, identity), ({"steps": 10}, "previous.pt"))
            cp.save(folder, identity, dict(steps=30))
            path.write_bytes(b"")
            self.assertEqual(cp.restore(folder, identity)[0]["steps"], 10)
            torch.save(dict(identity={"task": "v21_full_frame_dense"}), path)
            with self.assertRaises(cp.Incompatible):
                cp.restore(folder, identity)

    def test_poll_and_packed_map_resume(self):
        batch = FlightBatch(CFG, 42, 2)
        first, second = batch.envs
        first.step([0., 0.])
        first.poll.q_start = np.array([1., 0.])
        first.poll.query_rem_s = .3
        second.discovered[:] = True
        second.poll.next_trigger_m = math.inf
        second.poll.q_start = None
        second.poll.query_rem_s = 0.
        state = batch.snapshot()
        for lane in state["lanes"]:
            json.dumps(lane["poll"], allow_nan=False)
            self.assertEqual(lane["cov400"].size, 20000)
        with TemporaryDirectory() as folder:
            cp.save(folder, {}, state)
            other = FlightBatch(CFG, 42, 2)
            other.restore(cp.restore(folder, {})[0])
        self.assertEqual(other.pool.assign([1, 0]), batch.pool.assign([1, 0]))
        self.assertTrue(math.isinf(other.envs[1].poll.next_trigger_m))
        np.testing.assert_array_equal(first.cov400, other.envs[0].cov400)
        a = first.step([.2, 0.])
        b = other.envs[0].step([.2, 0.])
        np.testing.assert_array_equal(a[0].vec, b[0].vec)
        self.assertEqual(a[1:], b[1:])

    def test_half_roll_and_wrapped_sac_continue_identically(self):
        # Small schedules exercise actual optimization and RNG after the first update.
        for factory in (PPO, SAC):
            def new():
                with patch("v22_fog.learners.Replay", return_value=cp.Replay(42, 5)):
                    learner = factory(CFG, 42, lanes=2)
                learner.cfg = replace(learner.cfg, rollout_size=4, mini_batch_size=2,
                                      update_epochs=1, warmup=2, batch_size=2)
                return learner

            def tick(agent, steps):
                current = frame([steps, steps+1])
                action, aux = agent.act(current, steps)
                loss = agent.observe(current, action, aux, transition([steps+1, steps+2]), steps)
                return action, loss, weight_hash(agent.actor)

            a = new()
            for step in (0, 2, 4):
                tick(a, step)
            self.assertEqual(a.updates, 2)
            with TemporaryDirectory() as folder:
                cp.save(folder, {}, dict(learner=a.snapshot(), rng=cp.rng_state()))
                if factory is SAC:
                    sample = a.replay.sample(2)
                expected = tick(a, 6)
                b = new()
                state, _ = cp.restore(folder, {})
                b.restore(state["learner"], 6)
                cp.restore_rng(state["rng"])
                if factory is SAC:
                    torch.testing.assert_close(sample, b.replay.sample(2))
                else:
                    self.assertEqual(len(b.pending), 1)
                actual = tick(b, 6)
                torch.testing.assert_close(expected[0], actual[0], atol=0, rtol=0)
                self.assertEqual(expected[1:], actual[1:])
                self.assertEqual(b.updates, 4 if factory is PPO else 3)
