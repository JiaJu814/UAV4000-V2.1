"""Training and trajectory recording for the seven L28–L34 policies."""
import os
import json, time, torch
from pathlib import Path
from dataclasses import asdict
import numpy as np
from uav_cont.uav_env import UAVContEnv
from uav_cont.maps import make_map
from uav_cont import terminal, uav_env
from uav_cont.training_config import ContinuousTrainConfig
from uav_cont.agents import networks, ContinuousPPO
from uav_cont.agents import ContinuousA2C, TD3, DDPG, SAC, DiscreteDoubleDQN, discrete_dqn, replay_cont
from uav_cont.agents.discrete_dqn import DiscreteReplay, direction_table
from uav_cont.agents.replay_cont import ContinuousReplay

def write(p, x):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=1), encoding='utf8')
    for i in range(20):
        try:
            tmp.replace(p)
            return
        except PermissionError:
            time.sleep(0.1)
    tmp.replace(p)

def env_for(d, r, s):
    if r not in uav_env.RADII:
        uav_env.RADII = (*uav_env.RADII, r)
    return UAVContEnv('DJI ' + d, r, s, map_mode='continuous')

def run(folder, d, r, s, name, k, agent, maps=range(3000, 3020), limit=600, callback=None):
    assert terminal.MAX_STEPS == limit == 600
    e = env_for(d, r, s)
    q = folder / str(k)
    q.mkdir(exist_ok=True)
    rows = []
    for m in maps:
        obs, _ = e.reset(seed=m, targets=make_map(m))
        xy = [e.pos.copy()]
        vel = [e.vel.copy()]
        left = [e.left_s.copy()]
        actions = []
        walls = []
        total = 0.0
        while not e.done:
            action = agent(e, obs)
            obs, rew, term, trunc, info = e.step(action)
            total += rew
            xy.append(e.pos.copy())
            left.append(e.left_s.copy())
            vel.append(e.vel.copy())
            actions.append(action)
            walls.append(bool(info['hit_wall']))
        t = e.steps
        assert abs(e.rx_s + e.left_s.sum() - e.required_s.sum()) < 1e-06 and e.rx_s <= t * 2.5 + 1e-06
        assert abs(info['total_energy_J'] + info['battery_remaining_J'] - e.spec.initial_full_energy_j) < 0.0001
        assert info['success'] == bool(not e.mask.any() and np.linalg.norm(e.pos) <= 20 and (e.remaining >= 0))
        p = q / f'{m}.npz'
        np.savez_compressed(p, xy=xy, left=left, targets=e.targets, vel=vel, actions=actions, wall=walls)
        rows.append(dict(d=d, r=r, s=s, a=name, k=k, m=m, limit=limit, steps=t, succ=int(info['success']), C=5 * info['collected_nodes'], svc=100 * info['service_fraction'], full=int(not e.mask.any()), wall=sum(walls), h=e.hover_s, rx=e.rx_s, km=e.distance_m / 1000, kj=info['total_energy_J'] / 1000, bat=info['battery_remaining_pct'], reward=total, timeout=int(trunc), file=p.as_posix()))
        if callback:
            callback(m)
    write(q / 'rows.json', rows)
    print(time.strftime('%H:%M:%S'), name, d, r, s, k, len(rows), 'ok', sum((x['succ'] for x in rows)), 'collection', np.mean([x['C'] for x in rows]), flush=True)
    return rows

def status(folder, **kw):
    write(folder / 'state.json', dict(updated=time.strftime('%H:%M:%S'), pid=os.getpid(), **kw))

def train(folder, d, r, s, name, checks, model, opts=None):
    import torch
    from uav_cont.agents import ContinuousPPO
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    cfg = ContinuousTrainConfig(steps=checks[-1], eval_every=checks[0], **opts or {})
    cfg.validate()
    write(folder / 'config.json', dict(d=d, r=r, seed=s, method=name, checks=checks, cfg=asdict(cfg), device='cpu', torch=torch.__version__, gpu=None))
    env = env_for(d, r, s)
    obs, _ = env.reset()
    agent, state, transform, reward = model(cfg, s, r)
    buf = []
    evaltime = 0.0

    def mark(stage):
        status(folder, phase=stage, step=i, total=checks[-1], seconds=round(time.perf_counter() - t0), eval_s=round(evaltime))
    for i in range(1, checks[-1] + 1):
        x = state(env, obs)
        a, lp, val = agent.act(x, explore=True)
        nxt, rew, term, trunc, info = env.step(transform(env, obs, a))
        done = term or trunc
        buf.append((x, a, lp, reward(env, obs, rew, info), val, done))
        obs = env.reset()[0] if done else nxt
        if len(buf) == cfg.rollout_size:
            loss = agent.update(tuple((np.asarray(z, dtype=np.float32) for z in zip(*buf))), 0.0 if done else agent.value(state(env, obs)))
            buf.clear()
            assert np.isfinite(loss)
            with open(folder / 'loss.csv', 'a') as f:
                print(i, loss, *agent.actor.log_std.detach().cpu().tolist(), sep=',', file=f)
            mark('训练')
        if i in checks:
            torch.save(agent.state_dict(), folder / f'{i}.pt')
            mark('验证')
            t = time.perf_counter()
            run(folder, d, r, s, name, i, lambda e, o: transform(e, o, agent.act(state(e, o), explore=False)))
            evaltime += time.perf_counter() - t
    mark('完成')

def feature(o):
    delta = 4000 * (o[4:6] if o[44] else -o[:2])
    dist = float(np.hypot(*delta))
    return (delta, dist)

def feature_state(e, o, r):
    x = np.empty(76, np.float32)
    x[:68] = o
    delta, d = feature(o)
    h = o[64:66]
    v = o[66:68]
    x[68:70] = delta / (d + 50)
    x[70] = 50 / (50 + d)
    x[71] = d <= (r if o[44] else 20)
    x[72] = h @ v
    x[73] = h[0] * v[1] - h[1] * v[0]
    x[74] = 1 - e.steps / 600
    x[75] = 10 / (10 + d)
    return x

def rotation(o, a):
    x, y = o[64:66]
    if x == 0 and y == 0:
        return a
    return np.array((x * a[0] - y * a[1], y * a[0] + x * a[1]), np.float32)

def dense(e, o, rew, info):
    return 0.1 * rew + 4.9 * info['reward_terms']['shaping'] + 1.2 * (e.rx_s - e.prev_rx) - 0.2

def build(name, device='cpu'):

    def model(cfg, s, r):
        networks.OBS_DIM = 76
        agent = ContinuousPPO(cfg, s, device)
        agent.actor.log_std.data.fill_(-1.2)

        def state(e, o):
            return feature_state(e, o, r)

        def transform(e, o, a):
            e.prev_rx = e.rx_s
            return rotation(o, a) if name.startswith('Frame') else a
        return (agent, state, transform, dense if 'Dense' in name else lambda e, o, rew, info: rew)
    return model

def init_dim():
    networks.OBS_DIM = discrete_dqn.OBS_DIM = replay_cont.OBS_DIM = 76
    DiscreteReplay.obs_dim = ContinuousReplay.obs_dim = 76
    DiscreteReplay.columns = 156
    ContinuousReplay.columns = 157

def a2c(cfg, s, r):
    init_dim()
    unit = ContinuousA2C(cfg, s, 'cpu')
    unit.actor.log_std.data.fill_(-1.2)

    def transform(e, o, a):
        e.prev_rx = e.rx_s
        return rotation(o, a)
    return (unit, lambda e, o: feature_state(e, o, r), transform, dense)

def make(name, cfg, s, device='cpu'):
    init_dim()
    agent = dict(TD3=TD3, DDPG=DDPG, SAC=SAC, Q8=DiscreteDoubleDQN, Q16=DiscreteDoubleDQN)[name](cfg, s, device)
    if name == 'Q16':
        agent.dirs = np.vstack((direction_table(8), [[v, 0.0] for v in [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.875]])).astype(np.float32)
    return agent

def off(folder, d, s, name, checks, r, options=None, device='cpu'):
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    disc = name.startswith('Q')
    cfg = ContinuousTrainConfig(steps=checks[-1], eval_every=checks[0], discrete_dirs=16 if name == 'Q16' else 8, **options or {})
    cfg.validate()
    write(folder / 'config.json', dict(d=d, r=r, seed=s, method=name, checks=checks, cfg=asdict(cfg), device=device, eval_device='cpu', gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None, torch=torch.__version__))
    rng = np.random.default_rng(s)
    e = env_for(d, r, s)
    o = e.reset()[0]
    agent = make(name, cfg, s, device)
    replay = (DiscreteReplay if disc else ContinuousReplay)(cfg.buffer_size, s, device)
    if device == 'cuda':
        assert disc and replay.data.is_cuda and all((p.is_cuda for m in [agent.online, agent.target] for p in m.parameters()))
        print('GPU', torch.cuda.get_device_name(0), replay.data.device, replay.data.shape, flush=True)
    x = feature_state(e, o, r)
    evaltime = 0.0

    def mark(stage):
        status(folder, phase=stage, step=i, total=cfg.steps, seconds=round(time.perf_counter() - t0), eval_s=round(evaltime))

    def predict(e, o):
        return rotation(o, agent.act(feature_state(e, o, r), explore=False))
    for i in range(1, cfg.steps + 1):
        if disc:
            a, idx = agent.act(x, step=i, explore=True)
        elif i <= cfg.warmup:
            a = rng.uniform(-1, 1, size=2).astype(np.float32)
        else:
            a = agent.act(x, explore=True)
        e.prev_rx = e.rx_s
        nxt, reward, term, trunc, info = e.step(rotation(o, a))
        y = feature_state(e, nxt, r)
        replay.add(x, idx if disc else a, dense(e, o, reward, info), y, term or trunc, trunc)
        if term or trunc:
            o = e.reset()[0]
            x = feature_state(e, o, r)
            if disc:
                agent.reset_exploration()
        else:
            x = y
            o = nxt
        if i > cfg.warmup and i % (cfg.q_train_freq if disc else cfg.train_freq) == 0:
            sample = replay.sample(cfg.q_batch_size if disc else cfg.batch_size)
            loss = agent.update(sample)
            if device == 'cuda' and (i == cfg.warmup + cfg.q_train_freq or i in checks):
                assert all((x.is_cuda for x in sample))
                write(folder / 'device.json', dict(step=i, model=str(next(agent.online.parameters()).device), target=str(next(agent.target.parameters()).device), replay=str(replay.data.device), replay_bytes=replay.data.numel() * replay.data.element_size(), size=len(replay), batches=[str(x.device) for x in sample], batch_size=len(sample[0]), allocated=torch.cuda.memory_allocated(), peak=torch.cuda.max_memory_allocated(), loss=loss))
            assert np.isfinite(loss)
            if i % 1000 == 0:
                with open(folder / 'loss.csv', 'a') as f:
                    print(i, loss, sep=',', file=f)
        if disc and i % cfg.target_every == 0:
            agent.sync()
        if i % 2000 == 0:
            mark('训练')
        if i in checks:
            torch.save(agent.state_dict(), folder / f'{i}.pt')
            mark('验证')
            t = time.perf_counter()
            with torch.random.fork_rng(devices=[]):
                if device == 'cuda':
                    from .policies import load_q_policy
                    run(folder, d, r, s, name, i, load_q_policy(folder / f'{i}.pt'))
                else:
                    run(folder, d, r, s, name, i, predict)
            evaltime += time.perf_counter() - t
    mark('完成')
