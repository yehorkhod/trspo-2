# Calculating π parallely

For number of points:
- 1 000 000
- 10 000 000
- 100 000 000
- 1 000 000 000
- 10 000 000 000
- 100 000 000 000

And number of parallel workers:
- 1
- 2
- 4
- 8
- 16
- 32
- 64
- 128

Using Monte Carlo method.

## Run

```bash
pip install -r requirements.txt
python main.py
```

Results are saved to `results/pi_monte_carlo_parallel_results.csv`.
