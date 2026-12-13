from .agents.replay import Replay

def train_q(env, agent, cfg, seed, on_eval, state=None, progress=None):
    if state is None:
        agent.reset_exploration()
        state = {'obs': env.reset()[0], 'step': 0, 'updates': 0, 'replay': Replay(cfg.buffer_size, seed)}
    while state['step'] < cfg.steps:
        a = agent.act(state['obs'], explore=True, step=state['step'])
        ns, r, t, u, info = env.step(a)
        state['replay'].add(state['obs'], a, r, ns, t, u)
        state['step'] += 1
        if t or u:
            agent.reset_exploration()
            state['obs'] = env.reset()[0]
        else:
            state['obs'] = ns
        if state['step'] > cfg.warmup and state['step'] % cfg.train_freq == 0 and len(state['replay']) >= cfg.batch_size:
            loss = agent.update(state['replay'].sample(cfg.batch_size))
            if progress:
                progress.loss = loss
            state['updates'] += 1
        if state['step'] % cfg.target_every == 0:
            agent.sync()
        if progress:
            progress.step(state, info, r, t or u)
        if state['step'] % cfg.eval_every == 0:
            on_eval(state)
    return state
