"""CPU inference for frozen 76-dimensional policies, no exploratory actions."""
from .training import ContinuousTrainConfig, make, rotation, feature_state, torch, np, direction_table, ContinuousPPO
from torch import nn
from torch.distributions import Normal
from uav_cont.config import MAX_STEPS, BASE_LAND_RADIUS_M

class FrameTrunk(nn.Sequential):

    def __init__(self):
        super().__init__(nn.Linear(76, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())

    def forward(self, states):
        if states.shape[-1] != 76:
            raise ValueError('FramePPO requires 76 features')
        x = states.clone()
        x[..., 4:64] *= 20 ** (-0.5)
        return super().forward(x)

class Actor(nn.Module):

    def __init__(self):
        super().__init__()
        self.body = FrameTrunk()
        self.mean = nn.Linear(256, 2)
        self.log_std = nn.Parameter(torch.full((2,), -1.2))

    def dist(self, states):
        mu = torch.tanh(self.mean(self.body(states)))
        std = self.log_std.clamp(-3, 1).exp().expand_as(mu)
        return Normal(mu, std)

class FramePPO(ContinuousPPO):
    """Inherit V2.1 PPO action sampling, GAE, update and checkpoint format."""

    def __init__(self, cfg, seed):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.device = torch.device('cpu')
        self.rng = np.random.default_rng(seed)
        self.actor = Actor()
        self.critic = nn.Sequential(FrameTrunk(), nn.Linear(256, 1))
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=cfg.ppo_lr)
        self.updates = 0

    def policy(self, env, obs):
        action = self.act(features(env, obs), explore=False)
        return rotate(obs, action)

def features(env, obs):
    """Append bounded local geometry, speed components and remaining step budget."""
    x = np.empty(76, np.float32)
    x[:68] = obs
    collecting = obs[44] > 0
    delta = 4000 * (obs[4:6] if collecting else -obs[:2])
    dist = float(np.hypot(*delta))
    heading, velocity = (obs[64:66], obs[66:68])
    x[68:70] = delta / (dist + 50)
    x[70] = 50 / (dist + 50)
    x[71] = dist <= (env.radius if collecting else BASE_LAND_RADIUS_M)
    x[72] = heading @ velocity
    x[73] = heading[0] * velocity[1] - heading[1] * velocity[0]
    x[74] = 1 - env.steps / MAX_STEPS
    x[75] = 10 / (dist + 10)
    return x

def rotate(obs, action):
    """Map a Gaussian sample into world axes. Only the simulator clips it."""
    x, y = obs[64:66]
    if x == 0 and y == 0:
        return action
    u, v = action
    return np.array((x * u - y * v, y * u + x * v), np.float32)

def load_actor(path):
    torch.set_num_threads(1)
    agent = FramePPO(ContinuousTrainConfig(), 0)
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data['actor']['body.0.weight'].shape[1] != 76:
        raise ValueError('Expected a FrameDense checkpoint, incompatible input dimension')
    agent.actor.load_state_dict(data['actor'])
    agent.actor.eval()
    return agent

def load_q_policy(path, expected=None):
    torch.set_num_threads(1)
    state = torch.load(path, map_location='cpu', weights_only=True)['online']
    n = len(state['1.bias'])
    if n not in (8, 16) or (expected and n != expected):
        raise ValueError('Use an L09 Q8 or Q16 checkpoint')
    q = nn.Sequential(FrameTrunk(), nn.Linear(256, n))
    q.load_state_dict(state)
    q.eval()
    table = direction_table(8)
    if n == 16:
        speeds = (0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.875)
        table = np.vstack((table, [[v, 0] for v in speeds])).astype(np.float32)

    @torch.no_grad()
    def act(env, obs):
        state = torch.as_tensor(features(env, obs), dtype=torch.float32)[None, :]
        index = int(q(state).argmax(dim=-1).item())
        return rotate(obs, table[index])
    return act

def policy(a, p, r, s):
    if a in ('PPO', 'A2C'):
        return load_actor(p).policy
    if a.startswith('Q'):
        return load_q_policy(p, int(a[1:]))
    unit = make(a, ContinuousTrainConfig(), s)
    unit.actor.load_state_dict(torch.load(p, map_location='cpu', weights_only=True)['actor'])
    return lambda e, o: rotation(o, unit.act(feature_state(e, o, r), explore=False))
