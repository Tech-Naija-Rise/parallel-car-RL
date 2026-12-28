import torch

from car_rl.evolution import EvolutionTrainer


def test_small_training_generation_completes():
    trainer = EvolutionTrainer(
        population_size=2,
        chunk_size=1,
        episodes_steps=4,
        device="cpu",
        seed=1,
    )
    metrics = trainer.train_generation()
    assert metrics["generation"] == 1
    assert metrics["population"] == 2
    assert torch.isfinite(torch.tensor(metrics["mean_reward"]))
