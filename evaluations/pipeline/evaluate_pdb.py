"""Clean CLI for monomer / motif backbone evaluation using ProteinMPNN + ESMFold."""
import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(EVAL_DIR)
for _p in (SCRIPT_DIR, EVAL_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline_pdb import Pipeline
from inverse_fold_models.proteinmpnn import ProteinMPNN
from fold_models.esmfold import ESMFold


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate generated protein backbones with ProteinMPNN + ESMFold."
    )
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing generated .pdb files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save sequences, refolds, and metrics")
    parser.add_argument("--num_samples", type=int, default=8, help="Number of ProteinMPNN sequences per backbone (default: 8)")
    parser.add_argument("--mode", type=str, default="base", choices=["base", "motif", "binder"], help="Inverse folding fixed-position mode (default: base)")
    parser.add_argument("--motif_filepath", type=str, default=None, help="Optional native motif PDB path for motif evaluation")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    inverse_fold_model = ProteinMPNN(num_samples=args.num_samples)
    fold_model = ESMFold()
    pipeline = Pipeline(inverse_fold_model, fold_model)

    info = {}
    if args.motif_filepath:
        info["motif_filepath"] = args.motif_filepath

    pipeline.evaluate(args.input_dir, args.output_dir, info=info, mode=args.mode)


if __name__ == "__main__":
    main()
