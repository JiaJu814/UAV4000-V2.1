"""D04 candidate reward. Remove target-based shaping from both totals."""
from v22_fog.reward import StepGoal, rewards
from v22_fog.config import FogConfig


def public_reward(*, k_done, step_energy_j, hit_wall, terminal, dt_rx_s,
                  query_completed, new_cells, new_found, ep_cov_r, ep_nf_r):
    # Absent target makes both shaping paths exactly zero, including return.
    return rewards(FogConfig("bilinear"),StepGoal(None,0.),None,
                   k_done=k_done,step_energy_j=step_energy_j,hit_wall=hit_wall,
                   terminal=terminal,dt_rx_s=dt_rx_s,query_completed=query_completed,
                   new_cells=new_cells,new_found=new_found,ep_cov_r=ep_cov_r,ep_nf_r=ep_nf_r)
