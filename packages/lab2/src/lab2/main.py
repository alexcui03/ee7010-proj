import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Microsoft YaHei'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['mathtext.fontset'] = 'cm'

def build_fuzzy_controller():
    # input: speed
    speed = ctrl.Antecedent(np.arange(0, 101, 1),'speed')
    speed['low']= fuzz.trimf(speed.universe, [0, 0, 50])
    speed['medium'] = fuzz.trimf(speed.universe, [0, 50, 100])
    speed['high'] = fuzz.trimf(speed.universe, [50, 100,100])

    # input: distance
    distance = ctrl.Antecedent(np.arange(0, 201, 1),'distance')
    distance['close'] = fuzz.trimf(distance.universe, [0, 0, 100])
    distance['medium'] = fuzz.trimf(distance.universe, [0, 100, 200])
    distance['far'] = fuzz.trimf(distance.universe, [100, 200, 200])

    # output: braking force
    braking_force = ctrl.Consequent(np.arange(0, 101, 1), 'braking_force')
    braking_force['low'] = fuzz.trimf(braking_force.universe, [0, 0, 50])
    braking_force['medium'] = fuzz.trimf(braking_force.universe, [0, 50, 100])
    braking_force['high'] = fuzz.trimf(braking_force.universe, [50, 100, 100])

    # rule set
    rules = [
        ctrl.Rule(speed['low'] & distance['close'], braking_force['medium']),
        ctrl.Rule(speed['low'] & distance['medium'], braking_force['low']),
        ctrl.Rule(speed['low'] & distance['far'], braking_force['low']),

        ctrl.Rule(speed['medium'] & distance['close'], braking_force['high']),
        ctrl.Rule(speed['medium'] & distance['medium'], braking_force['medium']),
        ctrl.Rule(speed['medium'] & distance['far'], braking_force['low']),

        ctrl.Rule(speed['high'] & distance['close'], braking_force['high']),
        ctrl.Rule(speed['high'] & distance['medium'], braking_force['high']),
        ctrl.Rule(speed['high'] & distance['far'], braking_force['medium'])
    ]

    brake_ctrl = ctrl.ControlSystem(rules)
    braking = ctrl.ControlSystemSimulation(brake_ctrl)

    return braking, braking_force

def simulation(braking: ctrl.ControlSystemSimulation, speed, distance):
    result_v, result_d, result_f = [], [], []

    v = speed
    d = distance
    dt = 0.01
    k = 0.5
    t = np.arange(0, 10, dt)

    for _ in t:
        braking.input['speed'] = np.clip(v, 0, 100)
        braking.input['distance'] = np.clip(d, 0, 200)

        braking.compute()
        force = braking.output['braking_force']

        result_v.append(v)
        result_d.append(d)
        result_f.append(force)

        a = force * k
        v = max(v - a * dt, 0.0)
        d = d - v * dt

    return t, np.array(result_v), np.array(result_d), np.array(result_f)

def main():
    braking, braking_force = build_fuzzy_controller()

    braking.input['speed'] = 80
    braking.input['distance'] = 150

    braking.compute()
    print(f"Braking Force: {braking.output['braking_force']:.2f}")

    braking_force.view(sim=braking)
    plt.show()

    # Simulation
    t, v1, d1, f1 = simulation(braking, 80, 200)
    t, v2, d2, f2 = simulation(braking, 80, 150)
    t, v3, d3, f3 = simulation(braking, 80, 60)
    t, v4, d4, f4 = simulation(braking, 80, 10)

    # Plot
    plt.plot(t, d1, label='d = 200')
    plt.plot(t, d2, label='d = 150')
    plt.plot(t, d3, label='d = 60')
    plt.plot(t, d4, label='d = 10')
    plt.title('Fuzzy Controller Simulation')
    plt.xlabel('Time')
    plt.ylabel('Distance')
    plt.legend()
    plt.show()

    plt.plot(t, f1, label='d = 200')
    plt.plot(t, f2, label='d = 150')
    plt.plot(t, f3, label='d = 60')
    plt.plot(t, f4, label='d = 10')
    plt.title('Fuzzy Controller Simulation')
    plt.xlabel('Time')
    plt.ylabel('Force')
    plt.legend()
    plt.show()

if __name__ == '__main__':
    main()
