"""Unconditional and secondary-structure-conditioned inference script for OriginFlow."""
import os
import sys
import time
from datetime import datetime
import numpy as np
import hydra
import torch
import GPUtil
from pytorch_lightning import Trainer
from omegaconf import DictConfig, OmegaConf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments import utils as eu
from models.flow_module import FlowModule
from utils import set_global_seed

torch.set_float32_matmul_precision('high')
log = eu.get_pylogger(__name__)


def resolve_path(p: str) -> str:
    if os.path.isabs(p) or os.path.exists(p):
        return p
    # Resolve relative to experiments/ (legacy convention) or repo root
    cand_exp = os.path.normpath(os.path.join(os.path.dirname(__file__), p))
    if os.path.exists(cand_exp):
        return cand_exp
    return os.path.normpath(os.path.join(REPO_ROOT, p.lstrip('./')))


class Sampler:

    def __init__(self, cfg: DictConfig):
        """Initialize sampler.

        Args:
            cfg: inference config.
        """
        if parsed_args.design_task == 'monomer' and parsed_args.model == 'motif':
            ckpt_path = resolve_path(cfg.inference.ckpt_motif_path)
            cfg.design_task = 'monomer'
        elif parsed_args.design_task == 'monomer' and parsed_args.model == 'base':
            ckpt_path = resolve_path(cfg.inference.ckpt_path)
            cfg.design_task = 'monomer'
        elif parsed_args.design_task == 'monomer' and parsed_args.model == 'motif_base_ss':
            ckpt_path = resolve_path(cfg.inference.ckpt_path)
            cfg.design_task = 'monomer'
        elif parsed_args.design_task == 'homomer':
            ckpt_path = resolve_path(cfg.inference.ckpt_motif_path)
            cfg.design_task = 'homomer'
        else:
            cfg.design_task = 'monomer_ss'
            ckpt_path = resolve_path(cfg.inference.ckpt_path)

        OmegaConf.set_struct(cfg, False)
        cfg.experiment.checkpointer.dirpath = './'

        self._cfg = cfg
        self._infer_cfg = cfg.inference
        self._samples_cfg = self._infer_cfg.samples
        seed = self._infer_cfg.seed if self._infer_cfg.seed is not None else 42
        set_global_seed(int(seed))
        self._rng = np.random.default_rng(int(seed))

        out_root = self._infer_cfg.output_dir
        if not os.path.isabs(out_root):
            out_root = os.path.normpath(os.path.join(os.path.dirname(__file__), out_root))

        self._ckpt_name = os.path.splitext(os.path.basename(ckpt_path))[0]
        self._output_dir = os.path.join(
            out_root,
            self._ckpt_name,
            f"{self._infer_cfg.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
        os.makedirs(self._output_dir, exist_ok=True)
        log.info(f'Saving results to {self._output_dir}')
        config_path = os.path.join(self._output_dir, 'config.yaml')
        with open(config_path, 'w') as f:
            OmegaConf.save(config=self._cfg, f=f)
        log.info(f'Saving inference config to {config_path}')

        self._flow_module = FlowModule.load_from_checkpoint(
            checkpoint_path=ckpt_path, strict=True
        )
        self._flow_module.eval()
        self._flow_module.design_task = cfg.design_task
        self._flow_module._cfg = self._cfg
        self._flow_module._infer_cfg = self._infer_cfg
        self._flow_module._samples_cfg = self._samples_cfg
        self._flow_module._output_dir = self._output_dir
        self._flow_module.interpolant._cfg.temp = self._infer_cfg.lam


    def run_sampling(self):
        devices = GPUtil.getAvailable(
            order='memory', limit = 8)[:self._infer_cfg.num_gpus]
        log.info(f"Using devices: {devices}")
        eval_dataset = eu.LengthDataset(self._samples_cfg)
        dataloader = torch.utils.data.DataLoader(
            eval_dataset, batch_size=1, shuffle=False, drop_last=False)
        trainer = Trainer(
            accelerator="gpu",
            devices=devices,
            precision=32, #'16-mixed'
        )

        trainer.predict(self._flow_module, dataloaders=dataloader)




@hydra.main(version_base=None, config_path="../configs", config_name="inference_base_ss")
def run_ss(cfg: DictConfig) -> None:
    lam = [cfg.inference.lam if cfg.inference.lam is not None else 1.0]
    file_path = resolve_path(getattr(cfg.inference, 'ss_file_path', '../data/alphabeta.txt'))

    with open(file_path, 'r') as f:
        lines = f.readlines()

        for line in lines:
            if not line.strip():
                continue
            pdb_name, ss_list_str = line.strip().split(' ', 1)
            for l0 in lam:
                cfg.inference.lam = l0
                cfg.pdb_name = pdb_name
                cfg.ss_list_str = ss_list_str

                log.info(f'Starting inference with {cfg.inference.num_gpus} GPUs')
                start_time = time.time()
                sampler = Sampler(cfg)
                sampler.run_sampling()
                elapsed_time = time.time() - start_time
                log.info(f'Finished in {elapsed_time:.2f}s')


@hydra.main(version_base=None, config_path="../configs", config_name="inference_unmotif")
def run(cfg: DictConfig) -> None:
    lam = [cfg.inference.lam if cfg.inference.lam is not None else 1.0]
    for l0 in lam:
        cfg.inference.lam = l0
        log.info(f'Starting inference with {cfg.inference.num_gpus} GPUs')
        start_time = time.time()
        sampler = Sampler(cfg)
        sampler.run_sampling()
        elapsed_time = time.time() - start_time
        log.info(f'Finished in {elapsed_time:.2f}s')


@hydra.main(version_base=None, config_path="../configs", config_name="inference_unbase")
def run_base(cfg: DictConfig) -> None:
    lam = [cfg.inference.lam if cfg.inference.lam is not None else 1.0]
    for l0 in lam:
        cfg.inference.lam = l0
        log.info(f'Starting inference with {cfg.inference.num_gpus} GPUs')
        start_time = time.time()
        sampler = Sampler(cfg)
        sampler.run_sampling()
        elapsed_time = time.time() - start_time
        log.info(f'Finished in {elapsed_time:.2f}s')


@hydra.main(version_base=None, config_path="../configs", config_name="inference_base_ss")
def run_unwithbasess(cfg: DictConfig) -> None:
    lam = [cfg.inference.lam if cfg.inference.lam is not None else 1.0]
    for l0 in lam:
        cfg.inference.lam = l0
        log.info(f'Starting inference with {cfg.inference.num_gpus} GPUs')
        start_time = time.time()
        sampler = Sampler(cfg)
        sampler.run_sampling()
        elapsed_time = time.time() - start_time
        log.info(f'Finished in {elapsed_time:.2f}s')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--design_task', type=str, default='monomer', choices=['monomer', 'monomer_ss', 'homomer'], help='Design task type')
    parser.add_argument('--model', type=str, default='motif', choices=['motif', 'base', 'motif_base_ss'], help='Checkpoint model type')

    args, hydra_overrides = parser.parse_known_args()
    # Keep only Hydra overrides in sys.argv so Hydra parses them cleanly
    sys.argv = [sys.argv[0]] + hydra_overrides

    global parsed_args
    parsed_args = args

    set_global_seed(42)
    if (args.design_task == 'monomer' or args.design_task == 'homomer') and args.model == 'motif':
        run()
    elif (args.design_task == 'monomer' or args.design_task == 'homomer') and args.model == 'base':
        run_base()
    elif args.design_task == 'monomer' and args.model == 'motif_base_ss':
        run_unwithbasess()
    elif args.design_task == 'monomer_ss':
        run_ss()
