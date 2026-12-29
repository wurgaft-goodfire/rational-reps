"""A cached run is reused only while its recorded resolved config still matches: run dirs are
keyed by the *override string*, so editing a yaml default changes the task but not the path —
reuse must then retrain, never silently load artifacts trained on a different task."""
import os
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.code.analysis_utils import load_run
from src.code.config import Config
from src.code.data import init_dataset, kernel_hash
from src.code.eval import Evaluator
from src.code.train import _run_exists, resolve_config

# the bookkeeping keys conf/config.yaml excludes from a run's identity, for hand-built configs
EXCLUDE = ["run_key_exclude", "cache_dir", "run_dir", "output_dir", "overwrite", "training_kwargs.eval_steps"]


@dataclass
class _DS:
    """The only thing reuse needs from a dataset: the task tensor it will train on."""
    conditional: np.ndarray

    @property
    def P(self):
        return self.conditional


def _cfg(tmp_path, sigma, cache_dir=None):
    return Config(OmegaConf.create({
        "random_seed": 0, "overwrite": False, "emission_sigma": sigma,
        "cache_dir": cache_dir or str(tmp_path), "run_dir": str(tmp_path),
        "output_dir": str(tmp_path / "checkpoints"), "eval_file": "eval.npz", "run_key_exclude": EXCLUDE,
    }), make_run_dirs=True)


def test_stale_run_with_changed_config_is_wiped_not_reused(tmp_path):
    cfg = _cfg(tmp_path, sigma=2.5)
    assert not _run_exists(cfg, _DS(np.eye(3)))                                    # nothing on disk yet
    os.makedirs(os.path.join(cfg.cfg.output_dir, "100"))           # a 'finished' checkpoint
    assert _run_exists(cfg, _DS(np.eye(3)))                                        # same config -> reuse

    changed = _cfg(tmp_path, sigma=1.0)
    assert not _run_exists(changed, _DS(np.eye(3)))                                # config changed -> retrain
    assert os.listdir(changed.cfg.output_dir) == []                # ... and the stale run is wiped

    os.makedirs(os.path.join(changed.cfg.output_dir, "100"))
    assert _run_exists(changed, _DS(np.eye(3)))                                    # the new config now caches


def test_machine_local_keys_do_not_invalidate_a_run(tmp_path):
    cfg = _cfg(tmp_path, sigma=2.5)
    _run_exists(cfg, _DS(np.eye(3)))
    os.makedirs(os.path.join(cfg.cfg.output_dir, "100"))
    assert _run_exists(_cfg(tmp_path, sigma=2.5, cache_dir="/somewhere/else"), _DS(np.eye(3)))


def _cfg_eval(tmp_path, eval_steps):
    return Config(OmegaConf.create({
        "random_seed": 0, "overwrite": False, "emission_sigma": 2.5,
        "training_kwargs": {"eval_steps": eval_steps},
        "cache_dir": str(tmp_path), "run_dir": str(tmp_path),
        "output_dir": str(tmp_path / "checkpoints"), "eval_file": "eval.npz", "run_key_exclude": EXCLUDE,
    }), make_run_dirs=True)


def test_eval_cadence_does_not_invalidate_a_run(tmp_path):
    """Online eval reads fixed pre-sampled batches and draws no RNG, so how often it runs
    cannot change the trained weights — only the density of the history curve."""
    cfg = _cfg_eval(tmp_path, eval_steps=150)
    _run_exists(cfg, _DS(np.eye(3)))
    os.makedirs(os.path.join(cfg.cfg.output_dir, "100"))
    assert _run_exists(_cfg_eval(tmp_path, eval_steps=None), _DS(np.eye(3)))


def test_a_changed_task_tensor_invalidates_a_run(tmp_path):
    """The config string cannot see a code change to the task builder: a run whose conditional
    differs from the one on disk must retrain, not load weights fit to the old target."""
    cfg = _cfg(tmp_path, sigma=2.5)
    assert not _run_exists(cfg, _DS(np.eye(3)))
    os.makedirs(os.path.join(cfg.cfg.output_dir, "100"))           # a 'finished' checkpoint
    assert _run_exists(cfg, _DS(np.eye(3)))                        # same target -> reuse

    assert not _run_exists(cfg, _DS(np.ones((3, 3)) / 3))          # builder changed -> retrain
    assert os.listdir(cfg.cfg.output_dir) == []                    # ... and the stale run is wiped


def test_the_digest_tracks_the_training_target_not_the_oracle_s_view():
    """Runs train on the outcome distribution ``P``; ``conditional`` is the log-space object the
    geometry oracle factors. Changing how the oracle reads the task must not invalidate weights
    fit to an identical target."""
    @dataclass
    class _DS2:
        conditional: np.ndarray
        P: np.ndarray

    P = np.array([[0.5, 0.5], [0.25, 0.75]])
    same_task_new_oracle = _DS2(np.log(P) * 3.0, P)          # oracle rescaled, target untouched
    assert kernel_hash(_DS2(np.log(P), P)) == kernel_hash(same_task_new_oracle)
    assert kernel_hash(_DS2(np.log(P), P)) != kernel_hash(_DS2(np.log(P), P[::-1]))


def _saved_run(tmp_path, sample_mode, change):
    """The overrides, config and task of a finished run on disk, minus its network, whose kernel P
    was ``change(P)`` when it was trained."""
    overrides = ["runner=transformer", "setting=graph", "structure_kwargs.n=12", f"sample_mode={sample_mode}"]
    config = resolve_config(overrides, cache_dir=str(tmp_path), make_run_dirs=True)
    task, trained = init_dataset(config), init_dataset(config)
    trained.P = change(trained.P)
    assert kernel_hash(trained) != kernel_hash(task)
    _run_exists(config, trained)
    evaluator = Evaluator(config, trained)
    checkpoint = os.path.join(config.output_dir, "100")
    os.makedirs(checkpoint)
    evaluator.save({"loss": 0.0, "inputs": evaluator.inputs.numpy(), "targets": evaluator.targets.numpy()}, checkpoint, step=100)
    return overrides, config, task


@pytest.mark.parametrize("sample_mode", ["pointwise", "sequence"])
def test_float_rounding_of_the_task_does_not_invalidate_a_run(tmp_path, sample_mode):
    """A GPU and a CPU round the same kernel differently in float32: a run trained on one is read
    and reused on the other."""
    overrides, config, task = _saved_run(tmp_path, sample_mode, lambda P: torch.nextafter(P, torch.ones_like(P)))
    assert load_run(overrides, cache_dir=str(tmp_path))["step"] == 100
    assert _run_exists(config, task)
    assert os.listdir(config.output_dir) == ["100"]                # ... and nothing is wiped


@pytest.mark.parametrize("sample_mode", ["pointwise", "sequence"])
def test_a_saved_evaluation_of_another_task_invalidates_a_run(tmp_path, sample_mode):
    """The control: the same kernel values on shuffled rows are a different task."""
    overrides, config, task = _saved_run(tmp_path, sample_mode, lambda P: P.roll(1, 0))
    with pytest.raises(RuntimeError, match="resolved config or task"):
        load_run(overrides, cache_dir=str(tmp_path))
    assert not _run_exists(config, task)
    assert os.listdir(config.output_dir) == []
