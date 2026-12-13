def initial_energy(spec):
    return spec.task_available_energy_j - spec.takeoff_energy_j

def step_cost(spec, k):
    return spec.step_energy_j + k * spec.collection_energy_j

def return_cost(spec, pos):
    dist = abs(pos[0]) + abs(pos[1])
    return dist * spec.step_energy_j + spec.landing_energy_j
