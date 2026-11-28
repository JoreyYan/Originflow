"""
Script to generate native motif PDB file from full structure.
Usage: python generate_native_motif.py --pkl_path /path/to/1ycr.pkl --motif_region "B17-29" --output /path/to/output.pdb
"""

import os
import sys
import argparse
import numpy as np
import torch
import re

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import utils as du

try:
    from chroma.data.protein import Protein
    HAS_CHROMA = True
except:
    HAS_CHROMA = False
    print("Warning: Could not import chroma")


def parse_motif_region(motif_def):
    """
    Parse motif definition like 'A17-29' or '17-29'.

    Returns:
        tuple: (chain_id, start, end) where chain_id could be None
    """
    match = re.match(r'([A-Z])?(\d+)-(\d+)', motif_def.strip())
    if match:
        chain_id, start, end = match.groups()
        return chain_id, int(start), int(end)
    else:
        raise ValueError(f"Invalid motif definition: {motif_def}")


def extract_motif_from_pkl(pkl_path, motif_regions):
    """
    Extract motif region from pkl file.

    Args:
        pkl_path: Path to pkl file
        motif_regions: List of motif region strings like ["A17-29", "B10-25"]

    Returns:
        dict with extracted coordinates and info
    """
    # Load pkl
    ref_data = du.read_pkl(pkl_path)

    # Get modeled residues
    modeled_idx = ref_data['modeled_idx']
    atom_positions = np.take(ref_data['atom_positions'], modeled_idx, axis=0)  # [N_res, 37, 3]
    chain_index = np.take(ref_data['chain_index'], modeled_idx, axis=0)
    aatype = np.take(ref_data['aatype'], modeled_idx, axis=0)

    print(f"\nLoaded structure from {pkl_path}")
    print(f"  Total modeled residues: {len(modeled_idx)}")
    print(f"  Chains present: {np.unique(chain_index)}")

    # Parse all motif regions
    motif_masks = []
    for motif_region in motif_regions:
        chain_id, start, end = parse_motif_region(motif_region)
        print(f"\nProcessing motif region: {motif_region}")
        print(f"  Chain: {chain_id if chain_id else 'Any'}, Residues: {start}-{end}")

        # Create mask for this motif region
        # Note: residue numbering in PDB starts from 1, but array index starts from 0
        # We need to match based on the original residue numbering

        if chain_id:
            # Specific chain
            # This is tricky - we need to know the residue numbering scheme
            # For simplicity, assume continuous numbering within modeled_idx
            mask = np.zeros(len(modeled_idx), dtype=bool)
            # Match residues in range [start-1, end) (converting to 0-indexed)
            res_indices = np.arange(start-1, end)
            valid_indices = res_indices[res_indices < len(modeled_idx)]
            mask[valid_indices] = True
        else:
            # No chain specified, use absolute indexing
            mask = np.zeros(len(modeled_idx), dtype=bool)
            res_indices = np.arange(start-1, end)
            valid_indices = res_indices[res_indices < len(modeled_idx)]
            mask[valid_indices] = True

        print(f"  Mask sum: {mask.sum()} residues")
        motif_masks.append(mask)

    # Combine all motif masks
    combined_mask = np.zeros(len(modeled_idx), dtype=bool)
    for mask in motif_masks:
        combined_mask |= mask

    print(f"\nCombined motif mask:")
    print(f"  Total motif residues: {combined_mask.sum()}")
    print(f"  Motif positions: {np.where(combined_mask)[0]}")

    # Extract motif coordinates
    motif_positions = atom_positions[combined_mask]  # [N_motif, 37, 3]
    motif_chain_idx = chain_index[combined_mask]
    motif_aatype = aatype[combined_mask]

    return {
        'positions': motif_positions,
        'chain_idx': motif_chain_idx,
        'aatype': motif_aatype,
        'mask': combined_mask,
        'n_residues': combined_mask.sum()
    }


def save_motif_pdb_simple(motif_data, output_path):
    """Save motif as PDB file using simple writer."""
    positions = motif_data['positions']  # [N_res, 37, 3]
    aatype = motif_data['aatype']

    # Amino acid 3-letter codes
    restype_1to3 = {
        0: 'ALA', 1: 'ARG', 2: 'ASN', 3: 'ASP', 4: 'CYS',
        5: 'GLN', 6: 'GLU', 7: 'GLY', 8: 'HIS', 9: 'ILE',
        10: 'LEU', 11: 'LYS', 12: 'MET', 13: 'PHE', 14: 'PRO',
        15: 'SER', 16: 'THR', 17: 'TRP', 18: 'TYR', 19: 'VAL',
        20: 'UNK'
    }

    # Atom names for first 4 backbone atoms (N, CA, C, O)
    atom_names = ['N', 'CA', 'C', 'O']
    atom_indices = [0, 1, 2, 4]  # Indices in the 37-atom representation

    with open(output_path, 'w') as f:
        atom_serial = 1
        for res_idx, (res_pos, res_type) in enumerate(zip(positions, aatype)):
            res_name = restype_1to3.get(int(res_type), 'UNK')
            res_seq = res_idx + 1

            for atom_name, atom_idx in zip(atom_names, atom_indices):
                coord = res_pos[atom_idx]

                # Skip if coordinate is all zeros (missing atom)
                if np.allclose(coord, 0):
                    continue

                # Write ATOM record
                f.write(f"ATOM  {atom_serial:5d}  {atom_name:<3s} {res_name} A{res_seq:4d}    "
                       f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}"
                       f"  1.00  0.00           {atom_name[0]}\n")
                atom_serial += 1

        f.write("END\n")

    print(f"\n✓ Saved motif PDB to: {output_path}")
    print(f"  Total residues: {len(aatype)}")
    print(f"  Backbone atoms written: {atom_serial - 1}")


def save_motif_pdb_chroma(motif_data, output_path):
    """Save motif as PDB file using Chroma."""
    positions = motif_data['positions']  # [N_res, 37, 3]
    chain_idx = motif_data['chain_idx']
    aatype = motif_data['aatype']

    # Extract backbone atoms (N, CA, C, O)
    bb_indices = [0, 1, 2, 4]
    bb_positions = positions[:, bb_indices, :]  # [N_res, 4, 3]

    # Convert to tensors
    bb_tensor = torch.tensor(bb_positions).unsqueeze(0)  # [1, N_res, 4, 3]
    chain_tensor = torch.tensor(chain_idx).unsqueeze(0)  # [1, N_res]
    aatype_tensor = torch.tensor(aatype).unsqueeze(0)  # [1, N_res]

    # Create Protein object
    p = Protein.from_XCS(bb_tensor, chain_tensor, aatype_tensor)

    # Save to PDB
    p.to_PDB(output_path)

    print(f"\n✓ Saved motif PDB to: {output_path}")
    print(f"  Total residues: {len(aatype)}")


def main():
    parser = argparse.ArgumentParser(description='Generate native motif PDB from full structure')
    parser.add_argument('--pkl_path', type=str, required=True,
                       help='Path to pkl file (e.g., 1ycr.pkl)')
    parser.add_argument('--motif_region', type=str, required=True,
                       help='Motif region definition (e.g., "B17-29" or "17-29,30-40" for multiple regions)')
    parser.add_argument('--output', type=str, required=True,
                       help='Output PDB file path')
    parser.add_argument('--use_chroma', action='store_true',
                       help='Use Chroma library to save PDB (if available)')

    args = parser.parse_args()

    # Check inputs
    assert os.path.exists(args.pkl_path), f"PKL file not found: {args.pkl_path}"

    # Parse motif regions (can be comma-separated)
    motif_regions = [r.strip() for r in args.motif_region.split(',')]

    print("="*80)
    print("NATIVE MOTIF PDB GENERATOR")
    print("="*80)
    print(f"Input PKL: {args.pkl_path}")
    print(f"Motif regions: {motif_regions}")
    print(f"Output: {args.output}")

    # Extract motif
    motif_data = extract_motif_from_pkl(args.pkl_path, motif_regions)

    # Create output directory if needed
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)

    # Save PDB
    if args.use_chroma and HAS_CHROMA:
        save_motif_pdb_chroma(motif_data, args.output)
    else:
        if not HAS_CHROMA:
            print("\nNote: Using simple PDB writer (Chroma not available)")
        save_motif_pdb_simple(motif_data, args.output)

    print("\n" + "="*80)
    print("DONE")
    print("="*80)
    print(f"You can visualize the motif with:")
    print(f"  pymol {args.output}")


if __name__ == '__main__':
    main()
