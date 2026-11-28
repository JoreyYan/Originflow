"""Point-group symmetry-constrained inference script for OriginFlow."""
import os
import sys
import time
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
    cand_exp = os.path.normpath(os.path.join(os.path.dirname(__file__), p))
    if os.path.exists(cand_exp):
        return cand_exp
    return os.path.normpath(os.path.join(REPO_ROOT, p.lstrip('./')))


class Sampler:

    def __init__(self, cfg: DictConfig):
        ckpt_path = resolve_path(cfg.inference.ckpt_path)
        OmegaConf.set_struct(cfg, False)
        cfg.experiment.checkpointer.dirpath = './'

        self._cfg = cfg
        self._infer_cfg = cfg.inference
        self._samples_cfg = self._infer_cfg.samples
        seed = int(self._infer_cfg.seed) if self._infer_cfg.seed is not None else 42
        set_global_seed(seed)
        self._rng = np.random.default_rng(seed)

        out_root = self._infer_cfg.output_dir
        if not os.path.isabs(out_root):
            out_root = os.path.normpath(os.path.join(os.path.dirname(__file__), out_root))

        self._ckpt_name = os.path.splitext(os.path.basename(ckpt_path))[0]
        self._output_dir = os.path.join(out_root, self._ckpt_name, self._infer_cfg.name)
        os.makedirs(self._output_dir, exist_ok=True)
        log.info(f'Saving results to {self._output_dir}')
        config_path = os.path.join(self._output_dir, 'config.yaml')
        with open(config_path, 'w') as f:
            OmegaConf.save(config=self._cfg, f=f)

        self._flow_module = FlowModule.load_from_checkpoint(checkpoint_path=ckpt_path, strict=True)
        self._flow_module.eval()
        self._flow_module._cfg = self._cfg
        self._flow_module._infer_cfg = self._infer_cfg
        self._flow_module._samples_cfg = self._samples_cfg
        self._flow_module._output_dir = self._output_dir
        self._flow_module.interpolant._cfg.temp = self._infer_cfg.lam

    def run_sampling(self):
        devices = GPUtil.getAvailable(order='memory', limit=8)[:self._infer_cfg.num_gpus]
        log.info(f"Using devices: {devices}")
        eval_dataset = eu.LengthDataset(self._samples_cfg)
        dataloader = torch.utils.data.DataLoader(
            eval_dataset, batch_size=1, shuffle=False, drop_last=False
        )
        trainer = Trainer(accelerator="gpu", devices=devices, precision=32)
        trainer.predict(self._flow_module, dataloaders=dataloader)


@hydra.main(version_base=None, config_path="../configs", config_name="inference_sym")
def run(cfg: DictConfig) -> None:
    sym_spec = cfg.inference.sym if cfg.inference.sym else 'C4'
    syms = [s.strip() for s in str(sym_spec).split(',') if s.strip()]
    for sym in syms:
        cfg.inference.sym = sym
        log.info(f'Starting symmetry inference ({sym}) with {cfg.inference.num_gpus} GPUs')
        start_time = time.time()
        sampler = Sampler(cfg)
        sampler._flow_module.design_task = 'sym'
        sampler.run_sampling()
        log.info(f'Finished {sym} in {time.time() - start_time:.2f}s')


if __name__ == '__main__':
    run()
