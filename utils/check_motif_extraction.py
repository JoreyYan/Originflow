"""
Script to verify motif extraction and RMSD calculation.
Usage: python check_motif_extraction.py --design_dir /path/to/designs --native_motif /path/to/native.pdb
"""

import os
import sys
import argparse
import numpy as np
import torch
from glob import glob

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from chroma.data.protein import Protein
except:
    print("Warning: Could not import chroma, will use basic PDB parsing")


def parse_pdb_simple(pdb_file):
    """Simple PDB parser to extract backbone coordinates."""
    coords = []
    atom_names = []

    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith('ATOM'):
                atom_name = line[12:16].strip()
                if atom_name in ['N', 'CA', 'C', 'O']:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    coords.append([x, y, z])
                    atom_names.append(atom_name)

    coords = np.array(coords)
    return {'coords': coords, 'atom_names': atom_names, 'n_residues': len(coords) // 4}


def extract_motif_coords(pdb_file, mask_file):
    """Extract motif region coordinates using mask."""
    # Parse PDB
    pdb_data = parse_pdb_simple(pdb_file)
    coords = pdb_data['coords']
    n_residues = pdb_data['n_residues']

    # Load mask
    mask = np.loadtxt(mask_file)
    print(f"  Mask shape: {mask.shape}")
    print(f"  Mask sum (motif residues): {mask.sum()}")
    print(f"  Total residues in PDB: {n_residues}")

    # Check mask length
    if len(mask) != n_residues:
        print(f"  ⚠️  WARNING: Mask length ({len(mask)}) != PDB residues ({n_residues})")
        return None

    # Expand mask to atoms (N, CA, C, O for each residue)
    atom_mask = np.repeat(mask, 4)

    # Check if mask is boolean or index-based
    if mask.dtype == bool or np.all((mask == 0) | (mask == 1)):
        atom_mask = atom_mask.astype(bool)
    else:
        print(f"  ⚠️  WARNING: Mask contains non-boolean values: {np.unique(mask)}")
        atom_mask = atom_mask > 0.5

    print(f"  Atom mask sum: {atom_mask.sum()}")
    print(f"  Expected atoms (mask_sum * 4): {mask.sum() * 4}")

    # Extract motif coordinates
    motif_coords = coords[atom_mask]

    return motif_coords


def calculate_rmsd(coords1, coords2):
    """Calculate RMSD between two sets of coordinates."""
    if coords1.shape != coords2.shape:
        print(f"  ❌ Shape mismatch: {coords1.shape} vs {coords2.shape}")
        return None

    # Center both structures
    coords1_centered = coords1 - coords1.mean(axis=0)
    coords2_centered = coords2 - coords2.mean(axis=0)

    # Calculate RMSD
    diff = coords1_centered - coords2_centered
    rmsd = np.sqrt((diff ** 2).sum() / len(coords1))

    return rmsd


def save_motif_pdb(coords, output_file):
    """Save motif coordinates as PDB file."""
    n_residues = len(coords) // 4
    atom_names = ['N', 'CA', 'C', 'O'] * n_residues

    with open(output_file, 'w') as f:
        atom_idx = 1
        res_idx = 1
        for i, (coord, atom_name) in enumerate(zip(coords, atom_names)):
            f.write(f"ATOM  {atom_idx:5d}  {atom_name:<3s} ALA A{res_idx:4d}    "
                   f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}  1.00  0.00           {atom_name[0]}\n")
            atom_idx += 1
            if atom_name == 'O':
                res_idx += 1
        f.write("END\n")


def check_single_design(design_pdb, mask_file, native_pdb, output_dir):
    """Check a single design."""
    design_name = os.path.basename(design_pdb).replace('.pdb', '')
    print(f"\n{'='*80}")
    print(f"Checking: {design_name}")
    print(f"{'='*80}")

    # Extract motif from design
    print("\n1. Extracting motif from design...")
    design_motif_coords = extract_motif_coords(design_pdb, mask_file)
    if design_motif_coords is None:
        print("  ❌ Failed to extract motif from design")
        return None
    print(f"  ✓ Extracted {len(design_motif_coords)} atoms ({len(design_motif_coords)//4} residues)")

    # Load native motif
    print("\n2. Loading native motif...")
    native_data = parse_pdb_simple(native_pdb)
    native_coords = native_data['coords']
    print(f"  ✓ Native motif: {len(native_coords)} atoms ({len(native_coords)//4} residues)")

    # Check lengths match
    print("\n3. Checking length consistency...")
    if len(design_motif_coords) != len(native_coords):
        print(f"  ❌ Length mismatch!")
        print(f"     Design motif: {len(design_motif_coords)} atoms ({len(design_motif_coords)//4} residues)")
        print(f"     Native motif: {len(native_coords)} atoms ({len(native_coords)//4} residues)")
        return None
    print(f"  ✓ Lengths match: {len(design_motif_coords)} atoms")

    # Calculate RMSD
    print("\n4. Calculating RMSD...")
    rmsd = calculate_rmsd(design_motif_coords, native_coords)
    if rmsd is None:
        return None
    print(f"  ✓ RMSD: {rmsd:.3f} Å")

    # Interpretation
    print("\n5. RMSD Interpretation:")
    if rmsd < 1.0:
        print(f"  ✅ EXCELLENT (RMSD < 1.0 Å) - Motif is very well preserved")
    elif rmsd < 2.0:
        print(f"  ✅ GOOD (1.0 < RMSD < 2.0 Å) - Motif is reasonably preserved")
    elif rmsd < 3.0:
        print(f"  ⚠️  MARGINAL (2.0 < RMSD < 3.0 Å) - Motif has some distortion")
    elif rmsd < 5.0:
        print(f"  ⚠️  POOR (3.0 < RMSD < 5.0 Å) - Significant motif distortion")
    else:
        print(f"  ❌ FAILED (RMSD > 5.0 Å) - Motif is severely distorted or incorrectly extracted")

    # Save extracted motif for visualization
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        design_motif_file = os.path.join(output_dir, f'{design_name}_motif_extracted.pdb')
        save_motif_pdb(design_motif_coords, design_motif_file)
        print(f"\n6. Saved extracted motif to: {design_motif_file}")
        print(f"   You can visualize with PyMOL:")
        print(f"   pymol {design_motif_file} {native_pdb}")

    return {'design': design_name, 'rmsd': rmsd, 'n_atoms': len(design_motif_coords)}


def main():
    parser = argparse.ArgumentParser(description='Check motif extraction and RMSD calculation')
    parser.add_argument('--design_dir', type=str, required=True,
                       help='Directory containing generated design PDB files')
    parser.add_argument('--native_motif', type=str, required=True,
                       help='Path to native motif PDB file')
    parser.add_argument('--mask_dir', type=str, default=None,
                       help='Directory containing mask files (default: design_dir/motif_masks)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Directory to save extracted motifs (default: design_dir/motif_check)')
    parser.add_argument('--max_designs', type=int, default=10,
                       help='Maximum number of designs to check (default: 10)')

    args = parser.parse_args()

    # Set default paths
    if args.mask_dir is None:
        args.mask_dir = os.path.join(args.design_dir, 'motif_masks')
    if args.output_dir is None:
        args.output_dir = os.path.join(args.design_dir, 'motif_check')

    # Check inputs
    assert os.path.exists(args.design_dir), f"Design directory not found: {args.design_dir}"
    assert os.path.exists(args.native_motif), f"Native motif not found: {args.native_motif}"
    assert os.path.exists(args.mask_dir), f"Mask directory not found: {args.mask_dir}"

    print("="*80)
    print("MOTIF EXTRACTION VERIFICATION")
    print("="*80)
    print(f"Design directory: {args.design_dir}")
    print(f"Native motif: {args.native_motif}")
    print(f"Mask directory: {args.mask_dir}")
    print(f"Output directory: {args.output_dir}")

    # Find all design PDB files
    design_files = sorted(glob(os.path.join(args.design_dir, '*.pdb')))
    design_files = [f for f in design_files if 'motif_extracted' not in f]  # Skip previously extracted

    if len(design_files) == 0:
        print(f"\n❌ No PDB files found in {args.design_dir}")
        return

    print(f"\nFound {len(design_files)} design PDB files")
    print(f"Checking first {min(args.max_designs, len(design_files))} designs...")

    # Check each design
    results = []
    for i, design_file in enumerate(design_files[:args.max_designs]):
        design_name = os.path.basename(design_file).replace('.pdb', '')

        # Find corresponding mask file
        # Try different naming conventions
        possible_masks = [
            os.path.join(args.mask_dir, f'{design_name}_mask.npy'),
            os.path.join(args.mask_dir, f'{design_name}.npy'),
        ]

        mask_file = None
        for mask_path in possible_masks:
            if os.path.exists(mask_path):
                mask_file = mask_path
                break

        if mask_file is None:
            print(f"\n⚠️  Skipping {design_name}: mask file not found")
            print(f"   Tried: {possible_masks}")
            continue

        # Check this design
        result = check_single_design(design_file, mask_file, args.native_motif, args.output_dir)
        if result:
            results.append(result)

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    if len(results) == 0:
        print("❌ No designs were successfully checked")
        return

    rmsds = [r['rmsd'] for r in results]
    print(f"\nChecked {len(results)} designs:")
    print(f"  Mean RMSD: {np.mean(rmsds):.3f} Å")
    print(f"  Median RMSD: {np.median(rmsds):.3f} Å")
    print(f"  Min RMSD: {np.min(rmsds):.3f} Å")
    print(f"  Max RMSD: {np.max(rmsds):.3f} Å")
    print(f"  Std RMSD: {np.std(rmsds):.3f} Å")

    # Count by quality
    excellent = sum(1 for r in rmsds if r < 1.0)
    good = sum(1 for r in rmsds if 1.0 <= r < 2.0)
    marginal = sum(1 for r in rmsds if 2.0 <= r < 3.0)
    poor = sum(1 for r in rmsds if 3.0 <= r < 5.0)
    failed = sum(1 for r in rmsds if r >= 5.0)

    print(f"\nQuality distribution:")
    print(f"  ✅ Excellent (< 1.0 Å): {excellent}/{len(results)} ({excellent/len(results)*100:.1f}%)")
    print(f"  ✅ Good (1.0-2.0 Å): {good}/{len(results)} ({good/len(results)*100:.1f}%)")
    print(f"  ⚠️  Marginal (2.0-3.0 Å): {marginal}/{len(results)} ({marginal/len(results)*100:.1f}%)")
    print(f"  ⚠️  Poor (3.0-5.0 Å): {poor}/{len(results)} ({poor/len(results)*100:.1f}%)")
    print(f"  ❌ Failed (> 5.0 Å): {failed}/{len(results)} ({failed/len(results)*100:.1f}%)")

    # Save summary
    summary_file = os.path.join(args.output_dir, 'motif_rmsd_summary.csv')
    with open(summary_file, 'w') as f:
        f.write('design,rmsd,n_atoms,n_residues\n')
        for r in results:
            f.write(f"{r['design']},{r['rmsd']:.3f},{r['n_atoms']},{r['n_atoms']//4}\n")
    print(f"\n✓ Saved summary to: {summary_file}")

    print("\n" + "="*80)
    print("DIAGNOSIS")
    print("="*80)

    mean_rmsd = np.mean(rmsds)
    if mean_rmsd < 2.0:
        print("✅ Overall GOOD: Motif extraction appears to be working correctly")
    elif mean_rmsd < 5.0:
        print("⚠️  Overall MARGINAL: Some issues with motif preservation")
        print("   Possible causes:")
        print("   - Folding quality issues (try different folding parameters)")
        print("   - Motif constraints not strong enough during generation")
    else:
        print("❌ Overall FAILED: Serious issues detected")
        print("   Possible causes:")
        print("   - Mask file mismatch (wrong residues marked as motif)")
        print("   - Motif constraints not working during generation")
        print("   - Incorrect motif region definition")
        print("\n   Recommended actions:")
        print("   1. Check generated PDB *before* folding:")
        print("      - Visualize initial structure and verify motif is in correct position")
        print("   2. Verify mask files are correct:")
        print("      - Mask length should match total residues")
        print("      - Sum of mask should equal number of motif residues")
        print("   3. Check fixed_mask in generation code:")
        print("      - Ensure fixed_mask is correctly passed to hybrid_motif_sample")


if __name__ == '__main__':
    main()
