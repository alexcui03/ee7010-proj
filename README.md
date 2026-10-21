# Labs for EE7010

- lab1: PID Control (`packages/lab1/src/lab1/main.py`)
- lab2: Fuzzy Control (`packages/lab2/src/lab2/main.py`)
- lab3: Optimal Control
    - lab3a: Simple Model (`packages/lab3/src/lab3/main.py`)
    - lab3b: Complex Model (`packages/lab3/src/lab3/main_complex.py`)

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
```
