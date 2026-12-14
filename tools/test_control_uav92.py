import io
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch
from tools import control_uav92 as control

class TestControls(unittest.TestCase):
    def test_startup_limit(self):
        self.assertEqual(control.startup_limit(0, 0, 18), 2)
        self.assertEqual(control.startup_limit(16, 2, 18), 16)
        self.assertEqual(control.startup_limit(17, 0, 18), 18)
        self.assertEqual(control.startup_limit(9, 0, 10), 10)

    def test_start_does_not_duplicate_existing_training(self):
        with patch.object(control,'managed_processes',return_value=[MagicMock(pid=12)]), patch.object(control.subprocess,'Popen') as launch, redirect_stdout(io.StringIO()):
            control.start_all()
        launch.assert_not_called()

    def test_stop_dry_run_does_not_terminate(self):
        p=MagicMock(pid=12)
        p.cmdline.return_value=['python','uav92/train_eval.py','--run','9']
        with patch.object(control,'managed_processes',return_value=[p]), redirect_stdout(io.StringIO()):
            control.stop_all(dry_run=True)
        p.terminate.assert_not_called()

    def test_stop_controllers_before_workers_and_clears_own_lock(self):
        order=[]
        controller=MagicMock(pid=100)
        controller.cmdline.return_value=['python','tools/control_uav92.py','start']
        controller.terminate.side_effect=lambda:order.append('controller')
        worker=MagicMock(pid=101)
        worker.cmdline.return_value=['python','tools/resume_one_uav92.py','--run','9']
        worker.terminate.side_effect=lambda:order.append('worker')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            folder=root/'work/uav92_control';folder.mkdir(parents=True)
            (folder/'start.lock').write_text('{"pid":100}')
            with patch.object(control,'ROOT',root), patch.object(control,'managed_processes',return_value=[worker,controller]), patch.object(control.psutil,'wait_procs',return_value=([],[])), redirect_stdout(io.StringIO()):
                control.stop_all()
            self.assertEqual(order,['controller','worker'])
            self.assertFalse((folder/'start.lock').exists())

    def test_fresh_start_uses_checkpoint_and_finishes_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            from uav92.train_eval import DEFAULT_OUTPUT
            checkpoint=root/DEFAULT_OUTPUT/'DJI M4E_0_PPO_42_old/latest.pt'
            checkpoint.parent.mkdir(parents=True);checkpoint.write_bytes(b'snapshot')
            worker=MagicMock(pid=101)
            worker.stdout=['[time] task loaded\n']
            worker.poll.return_value=0
            def immediate_thread(*args, **kwargs):
                thread=MagicMock()
                thread.start.side_effect=lambda:kwargs['target'](*kwargs['args'])
                return thread
            with patch.object(control,'ROOT',root), patch.object(control,'managed_processes',return_value=[]), patch('tools.continuous_uav92.jobs',return_value=[('DJI M4E',0,'PPO',42)]), patch('tools.continuous_uav92.completed_folders',return_value={}), patch.object(control.subprocess,'Popen',return_value=worker) as launch, patch.object(control.threading,'Thread',side_effect=immediate_thread), patch.object(control.time,'sleep'), redirect_stdout(io.StringIO()):
                control.start_all()
            cmd=launch.call_args.args[0]
            self.assertIn('--resume',cmd)
            self.assertEqual(Path(cmd[cmd.index('--resume')+1]).read_bytes(),b'snapshot')
            self.assertFalse((root/'work/uav92_control/start.lock').exists())

if __name__=='__main__':unittest.main()

