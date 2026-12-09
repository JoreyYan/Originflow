"""Functional motif scaffolding inference script for OriginFlow."""
import os
import sys
import time
import random
import numpy as np
import hydra
import torch
import pandas as pd
import tqdm
from omegaconf import DictConfig, OmegaConf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments import utils as eu
from models.flow_module import FlowModule
from data import utils as du
from data.m2 import MotifSamplerMultiChain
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
        ckpt_dir = os.path.dirname(ckpt_path)
        try:
            ckpt_cfg = OmegaConf.load(os.path.join(ckpt_dir, 'config.yaml'))
            if 'model' in ckpt_cfg:
                del ckpt_cfg.model
            OmegaConf.set_struct(cfg, False)
            OmegaConf.set_struct(ckpt_cfg, False)
            cfg = OmegaConf.merge(cfg, ckpt_cfg)
        except Exception:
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
        log.info(f'Saving inference config to {config_path}')

        self._device = 'cuda:0' if (self._infer_cfg.use_gpu and torch.cuda.is_available()) else 'cpu'
        self._flow_module = FlowModule.load_from_checkpoint(
            checkpoint_path=ckpt_path, strict=True, map_location=self._device
        )
        self._flow_module.to(self._device)
        self._flow_module.eval()
        self._flow_module._infer_cfg = self._infer_cfg
        self._flow_module._samples_cfg = self._samples_cfg
        self._flow_module._output_dir = self._output_dir
        self._flow_module.interpolant._cfg.temp = self._infer_cfg.lam
        self._flow_module.interpolant._sample_cfg = self._flow_module._infer_cfg.interpolant.sampling

    def run_sampling(self, pdb_input_list, pkl_folder_path):
        from help.test_process_mc_input import process_input
        from chroma.data.protein import Protein

        device = self._device
        self._flow_module.interpolant.set_device(device)
        num_samples = int(self._samples_cfg.samples_per_length)

        for name, input_str, _total_lengths in pdb_input_list:
            ref_pdb = os.path.join(pkl_folder_path, f"{name.lower()}.pkl")
            ref_data = du.read_pkl(ref_pdb)
            domain = name.lower()

            sampler = MotifSamplerMultiChain(input_str)
            final_output = sampler.get_final_output()

            case_dir = os.path.join(self._output_dir, f'{domain}__motif_scaffolding')
            os.makedirs(case_dir, exist_ok=True)
            os.makedirs(os.path.join(case_dir, 'native'), exist_ok=True)
            os.makedirs(os.path.join(case_dir, 'motif_masks'), exist_ok=True)
            self._flow_module._output_dir = case_dir

            positions = np.take(ref_data['atom_positions'], ref_data['modeled_idx'], axis=0)[..., [0, 1, 2, 4], :]
            chain_index = np.take(ref_data['chain_index'], ref_data['modeled_idx'], axis=0)
            aatype = np.take(ref_data['aatype'], ref_data['modeled_idx'], axis=0)
            p_native = Protein.from_XCS(
                torch.tensor(positions).unsqueeze(0),
                torch.tensor(chain_index).unsqueeze(0),
                torch.tensor(aatype).unsqueeze(0),
            )
            p_native.to_PDB(os.path.join(case_dir, 'native', f'{domain}_motif_native.pdb'))

            _, _, _, indices_mask, _ = process_input(final_output, ref_data)
            np.savetxt(os.path.join(case_dir, 'motif_masks', f'{domain}_motif_native_mask.npy'), indices_mask)

            base_seed = int(self._infer_cfg.seed) if self._infer_cfg.seed is not None else 42
            log.info(f'Generating {num_samples} scaffolds for {domain} on {device}')
            for i in tqdm.tqdm(range(num_samples), desc=domain):
                out_pdb = os.path.join(case_dir, f'{domain}_motif_{i}.pdb')
                out_mask = os.path.join(case_dir, 'motif_masks', f'{domain}_motif_{i}_mask.npy')
                if os.path.exists(out_pdb) and os.path.exists(out_mask):
                    continue

                sampling_method = getattr(self._infer_cfg.interpolant.sampling, 'sampling_method', 'euler')
                for attempt in range(8):
                    try:
                        set_global_seed(base_seed * 10000 + i * 37 + attempt)
                        sampler = MotifSamplerMultiChain(input_str)
                        final_output = sampler.get_final_output()
                        init_motif, fixed_mask, aa_motifed, indices_mask, chain_ids = process_input(final_output, ref_data)

                        chain_idx = torch.tensor(chain_ids).unsqueeze(0)
                        fixed_mask = fixed_mask.unsqueeze(0)
                        bbatoms = torch.tensor(init_motif)[..., [0, 1, 2, 4], :].unsqueeze(0).to(device).float()
                        sample_length = bbatoms.shape[1]

                        X, C, S = self._flow_module.interpolant.hybrid_motif_sample(
                            1,
                            [sample_length],
                            self._flow_module.model,
                            chain_idx=chain_idx.to(device),
                            native_X=bbatoms.to(device),
                            fixed_mask=fixed_mask.to(device),
                            sampling_method=sampling_method,
                        )

                        native_aatype = torch.tensor(aa_motifed).unsqueeze(0).to(S.device)
                        S = native_aatype * fixed_mask.to(S.device)
                        p = Protein.from_XCS(X, C, S)

                        p.to_PDB(out_pdb)
                        np.savetxt(out_mask, fixed_mask.cpu().numpy())
                        np.savetxt(os.path.join(case_dir, 'motif_masks', f'{domain}_motif_{i}_Chain_mask.npy'), C.squeeze(0).cpu().numpy())
                        break
                    except Exception as exc:
                        log.warning(f'Retry {attempt + 1}/8 for {domain}_motif_{i} after error: {exc}')
                        if attempt == 7:
                            raise


@hydra.main(version_base=None, config_path="../configs", config_name="inference_motif")
def run(cfg: DictConfig) -> None:
    lam = [cfg.inference.lam if cfg.inference.lam is not None else 1.0]
    for l0 in lam:
        cfg.inference.lam = l0
        start_time = time.time()
        sampler = Sampler(cfg)

        csv_path = resolve_path(getattr(cfg.inference, 'csv_path', '../examples/motif_PDB_Input_Data.csv'))
        pkl_folder_path = resolve_path(getattr(cfg.inference, 'pkl_folder_path', '../examples/rf_pdb_pkl/'))
        df = pd.read_csv(csv_path)
        pdb_input_list = df[['Name', 'Input', 'TotalLength']].values.tolist()

        sampler.run_sampling(pdb_input_list, pkl_folder_path)
        log.info(f'Finished in {time.time() - start_time:.2f}s')


if __name__ == '__main__':
    run()
