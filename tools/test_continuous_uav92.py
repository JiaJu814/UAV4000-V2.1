import argparse
from uav92.concurrency import add_limit
import sys, subprocess, time, unittest
from tools.continuous_uav92 import Queue, jobs

class Worker:
    def __init__(self,code=None):self.code=code
    def poll(self):return self.code

class TestContinuous(unittest.TestCase):
    def test_full_plan_inheritance_and_refill(self):
        launched=[]
        def start(i,a):
            launched.append((i,a));return Worker()
        inherited={i:Worker() for i in (3,4,5,6,7,8,9,16,19)}
        q=Queue(jobs(),(0,1,2,51),inherited,start,limit=9)
        self.assertEqual(len(q.pending),91)
        self.assertEqual(q.tick(),[])
        inherited[3].code=0
        events=q.tick()
        self.assertEqual(events,[('complete',3),('start',10)])
        self.assertEqual(len(q.active),9)
        self.assertEqual(launched,[(10,0)])
        self.assertEqual(len(set(q.pending)|set(q.active)|q.completed),104)
        self.assertFalse(q.completed & set(q.active))
        self.assertFalse(set(q.pending) & set(q.active))

    def test_worker_options(self):
        parser = argparse.ArgumentParser()
        add_limit(parser)
        self.assertEqual(parser.parse_args([]).workers, 12)
        self.assertEqual(parser.parse_args(["--limit", "18"]).workers, 18)
        self.assertEqual(parser.parse_args(["--workers", "1"]).workers, 1)

    def test_default_twelve_and_refill(self):
        queue = Queue(list(range(24)), [], {}, lambda i, attempt: Worker())
        queue.tick()
        self.assertEqual(set(queue.active), set(range(12)))
        queue.active[4].code = 0
        self.assertEqual(queue.tick(), [('complete', 4), ('start', 12)])
        self.assertEqual(len(queue.active), 12)

    def test_failure_retries_then_continues(self):
        q=Queue(['a','b'],[],{},lambda i,a:Worker(1 if i==0 else 0),limit=1)
        while not q.done:q.tick()
        self.assertEqual(q.attempts[0],2)
        self.assertEqual(q.failed,{0:1})
        self.assertEqual(q.completed,{1})

    def test_real_process_finishes_and_next_starts(self):
        launched=[]
        def start(i,a):
            p=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(0.03)'])
            launched.append((i,time.monotonic()))
            return p
        q=Queue(['a','b','c'],[],{},start,limit=1)
        until=time.monotonic()+15
        while not q.done and time.monotonic()<until:
            q.tick();self.assertLessEqual(len(q.active),1);time.sleep(.01)
        self.assertTrue(q.done)
        self.assertEqual(q.completed,{0,1,2})
        self.assertEqual([i for i,t in launched],[0,1,2])

if __name__=='__main__':unittest.main()

