# Labs for EE7010

- lab1: PID Control (`packages/lab1/src/lab1/main.py`)
- lab2: Fuzzy Control (`packages/lab2/src/lab2/main.py`)
- lab3: Optimal Control
    - lab3a: Simple Model (`packages/lab3/src/lab3/main.py`)
    - lab3b: Complex Model (`packages/lab3/src/lab3/main_complex.py`)
- lab4: Model Predictive Control
    - lab4a: Simple Model (`packages/lab4/src/lab4/main.py`)
    - lab4b: Complex Model (`packages/lab4/src/lab4/main_complex.py`)
- lab5: Sliding Mode Control (`packages/lab4/src/lab4/main.py`)
- lab6: Adaptive Control (`packages/lab6/src/lab6/main.py`)
- lab7: Model Predictive Control (Velocity) (`packages/lab7/src/lab7/main.py`)
- lab8: Adaptive Control (Velocity) (`packages/lab8/src/lab8/main.py`)
- lab9: Realtime Model Predictive Control (Velocity) (`packages/lab9/src/lab9/main.py`)
- lab10: NN-based Control (`packages/lab10/src/lab10/main.py`)
- lab11: Fault Tolerant Control (`packages/lab11/src/lab11/main.py`)
- lab12: Path Planning (Dijkstra, A*, Bellman-Ford, D*, D*-Lite) (`packages/lab12/src/lab12/main.py`)
- lab13: RRT and RRT* Planning (`packages/lab13/src/lab13/main.py`)
- lab14: Bezier and Polynomial Curve (`packages/lab14/src/lab14/main.py`)
    - bezier: Bezier Curve
    - poly: Polynomial Curve
- lab15: Fuzzy Adaptive PID Control (`packages/lab15/src/lab15/main.py`)
- lab16: Fractional-Order PID Control (`packages/lab16/src/lab16/main.py`)
- lab17: PID Auto-Tuning
    - rl: Reinforcement Learning (`packages/lab17/src/lab17/rl.py`)
    - dt: Digital Twin (`packages/lab17/src/lab17/dt.py`)
    - nn: Neural Network (`packages/lab17/src/lab17/nn.py`)
- lab18: Acceleration Control (`packages/lab18/src/lab18/main.py`)
- lab19: CNN-based Vibration Detection (`packages/lab19/src/lab19/main.py`)
- lab20: MPC for Piezo System (`packages/lab20/src/lab20/main.py`)
- lab21: High-Precision Control of Piezo System (`packages/lab21/src/lab21/main.py`)
- lab22: AVC based on MPC and KF (`packages/lab22/src/lab22/main.py`)

## How to Run

**Requirements**
- Python 3.11
- Astral uv

Run the following script to setup the environment:
```bash
uv sync
```

To run a specific lab, run:
```bash
uv run --project packages/<lab> <script>
```

Examples:
```bash
uv run --project packages/lab1 lab1
uv run --project packages/lab2 lab2
uv run --project packages/lab3 lab3a
uv run --project packages/lab3 lab3b
uv run --project packages/lab4 lab4a
uv run --project packages/lab4 lab4b
uv run --project packages/lab5 lab5
uv run --project packages/lab6 lab6
uv run --project packages/lab7 lab7
uv run --project packages/lab8 lab8
uv run --project packages/lab9 lab9
uv run --project packages/lab10 lab10
uv run --project packages/lab11 lab11
uv run --project packages/lab12 lab12
uv run --project packages/lab13 lab13
uv run --project packages/lab14 poly
uv run --project packages/lab14 bezier
```
