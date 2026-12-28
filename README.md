# Parallel Car RL

A 2D top-down car-driving sandbox built with **Pygame** and **PyTorch**. Training uses batched, antithetic **Evolution Strategies (ES)**: each generation tests a population of neural-network parameter variations and updates one shared policy toward better driving behaviour.

## Why this approach?

There is an important difference between training 200,000 separate neural networks and evaluating 200,000 candidate variations of one policy. This project uses the second approach. It is much more practical: candidate policies are evaluated in batches, and the perturbations are processed in chunks so the entire population does not need to stay in memory.

Training runs the simulator and batched neural-network policies directly on the selected PyTorch device (CPU or CUDA), avoiding repeated CPU/GPU transfers. Pygame provides the separate visual playback window; it is not used to run every training environment.

## Setup (Windows CMD)

```cmd
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Install the PyTorch build that matches your machine. The standard command above installs the default PyPI build; for NVIDIA CUDA, use the matching command from the [official PyTorch install selector](https://pytorch.org/get-started/locally/).

## Train

```cmd
python -m car_rl.train --population 512 --chunk-size 256 --generations 100
```

The population is the total number of candidate policies evaluated per generation. It must be an even number because ES evaluates positive and negative perturbations in pairs.

To experiment with a much larger population:

```cmd
python -m car_rl.train --population 200000 --chunk-size 256 --generations 100 --device cuda
```

Start smaller and measure generation time and memory before using 200,000. A larger population is not automatically faster: it uses more simulation work per generation. Chunk size controls peak memory; population size controls total candidates.

Use CPU if CUDA is unavailable:

```cmd
python -m car_rl.train --population 2048 --chunk-size 128 --device cpu
```

Metrics are appended to `runs/metrics.jsonl`. Checkpoints are saved under `checkpoints/`.

## Watch the best policy

```cmd
python -m car_rl.play
```

## Tests

```cmd
pip install pytest
python -m pytest
```

## Current model

- Observation: heading alignment, lateral track offset, and speed.
- Actions: steering and throttle.
- Environment: vectorized circular track with collision detection and progress-based reward.
- Policy: small 4-32-32-2 multilayer perceptron.
- Optimizer: antithetic Evolution Strategies with chunked population evaluation.

This is a research starter, not a claim that 200,000 candidates will fit or run efficiently on every machine. Benchmark first, then tune population, chunk size, episode length, and network width.
