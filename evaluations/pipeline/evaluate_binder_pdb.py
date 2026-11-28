"""Clean CLI for target-conditioned binder evaluation using ProteinMPNN + ESMFold."""
import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(EVAL_DIR)
for _p in (SCRIPT_DIR, EVAL_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline_binder_pdb import Pipeline
from inverse_fold_models.proteinmpnn import ProteinMPNN
from fold_models.esmfold import ESMFold


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate target-conditioned binder backbones with ProteinMPNN + ESMFold."
    )
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing binder complex .pdb files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save sequences, refolds, and metrics")
    parser.add_argument("--num_samples", type=int, default=8, help="Number of ProteinMPNN sequences per backbone (default: 8)")
    parser.add_argument("--fixed_chains", type=str, default="A", help="Comma-separated fixed target chain IDs (e.g., 'A' or 'A,B')")
    parser.add_argument("--motif_filepath", type=str, default=None, help="Optional motif PDB path")
    parser.add_argument("--no_redesign_partaa", action="store_true", help="Disable partial-AA redesign flag")
    args = parser.parse_args()

    fixed_chains = [c.strip() for c in args.fixed_chains.split(",") if c.strip()]
    os.makedirs(args.output_dir, exist_ok=True)

    inverse_fold_model = ProteinMPNN(num_samples=args.num_samples)
    fold_model = ESMFold()
    pipeline = Pipeline(inverse_fold_model, fold_model)

    info = {}
    if args.motif_filepath:
        info["motif_filepath"] = args.motif_filepath

    pipeline.evaluate(
        args.input_dir,
        args.output_dir,
        fixed_chains=fixed_chains,
        info=info,
        redesign_partaa=not args.no_redesign_partaa,
    )


if __name__ == "__main__":
    main()
