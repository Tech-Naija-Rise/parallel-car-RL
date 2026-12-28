import argparse
import json
from pathlib import Path

from .evolution import EvolutionTrainer


def main():
    parser = argparse.ArgumentParser(description="Train a population of car-driving neural networks.")
    parser.add_argument("--population", type=int, default=512, help="Total candidates per generation; must be even.")
    parser.add_argument("--chunk-size", type=int, default=256, help="Perturbation pairs evaluated at a time.")
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--steps", type=int, default=900, help="Maximum simulation steps per episode.")
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-every", type=int, default=5)
    args = parser.parse_args()

    trainer = EvolutionTrainer(
        population_size=args.population,
        chunk_size=args.chunk_size,
        episodes_steps=args.steps,
        sigma=args.sigma,
        learning_rate=args.learning_rate,
        device=args.device,
        seed=args.seed,
    )
    Path("runs").mkdir(exist_ok=True)
    with open("runs/metrics.jsonl", "a", encoding="utf-8") as log:
        for _ in range(args.generations):
            metrics = trainer.train_generation()
            print(json.dumps(metrics), flush=True)
            log.write(json.dumps(metrics) + "\n")
            log.flush()
            if metrics["generation"] % args.save_every == 0:
                trainer.save()
    trainer.save()


if __name__ == "__main__":
    main()
