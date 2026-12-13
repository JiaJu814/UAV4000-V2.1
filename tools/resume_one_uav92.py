"""Load the optimized implementation, then use the normal resume CLI."""
import sys, inspect, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uav92.evaluate import evaluate
from uav92.agents.ppo import PPO
from uav92.train_eval import main
from uav92.config import environment_config
assert inspect.signature(evaluate).parameters['batch_size'].default==16
assert hasattr(PPO,'value') and hasattr(PPO,'act_batch')
print("Optimized implementation verified: batch_size=16, PPO actor-only act and value()",flush=True)
print("ENVIRONMENT",environment_config(),flush=True)
for name in ('evaluate.py','train_ppo.py','agents/ppo.py','agents/inference.py','checkpoint.py'):
    print("SOURCE",name,hashlib.sha256((ROOT/'uav92'/name).read_bytes()).hexdigest(),flush=True)
main()

