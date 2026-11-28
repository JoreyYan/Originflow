"""
Script to verify motif extraction and RMSD calculation for ESMFold results.
Adapted for the structure:
  output/motif_ss/{domain}__motif_ss_{timestamp}_{idx}/
    ├── native/{domain}_native_motif.pdb     # Full native structure
    ├── motif_masks/{domain}_motif_native_mask.npy  # Native mask
    ├── motif_masks/{domain}_motif_ss_0_mask.npy    # Design mask (shared)
    └── ESMfold_results_8/designs/*.pdb      # Folded designs

Usage:
  python check_motif_extraction_esmfold.py \
    --result_dir /path/to/1ycr__motif_ss_20251119_155910_0 \
    --domain 1ycr
"""

import os
import sys
import argparse
import numpy as np
from glob import glob

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_pdb_simple(pdb_file):
    """Simple PDB parser to extract all atom coordinates and full lines."""
    coords = []
    atom_lines = []
    ca_indices = []

    with open(pdb_file, 'r') as f:
        atom_idx = 0
        for line in f:
            if line.startswith('ATOM'):
                atom_name = line[12:16].strip()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coords.append([x, y, z])
                atom_lines.append(line.rstrip('\n'))

                # Track CA atom indices for alignment
                if atom_name == 'CA':
                    ca_indices.append(atom_idx)

                atom_idx += 1

    coords = np.array(coords)
    ca_indices = np.array(ca_indices)
    return {
        'coords': coords,
        'atom_lines': atom_lines,
        'n_atoms': len(coords),
        'n_residues': len(ca_indices),
        'ca_indices': ca_indices
    }


def extract_motif_coords(pdb_file, mask_file):
    """Extract motif region coordinates and lines using mask."""
    # Parse PDB
    pdb_data = parse_pdb_simple(pdb_file)
    coords = pdb_data['coords']
    atom_lines = pdb_data['atom_lines']
    ca_indices = pdb_data['ca_indices']
    n_residues = pdb_data['n_residues']

    # Load mask
    mask = np.loadtxt(mask_file)
    print(f"  Mask shape: {mask.shape}, sum: {int(mask.sum())} motif residues")
    print(f"  Total residues in PDB: {n_residues}")

    # Check mask length
    if len(mask) != n_residues:
        print(f"  ⚠️  WARNING: Mask length ({len(mask)}) != PDB residues ({n_residues})")
        return None

    # Convert to boolean
    if mask.dtype == bool or np.all((mask == 0) | (mask == 1)):
        res_mask = mask.astype(bool)
    else:
        print(f"  ⚠️  WARNING: Mask contains non-boolean values: {np.unique(mask)}")
        res_mask = mask > 0.5

    # Simple approach: mask[i] corresponds to i-th residue in PDB order
    # Extract only backbone atoms (N, CA, C, O) to ensure consistent atom counts
    backbone_atoms = {'N', 'CA', 'C', 'O'}
    motif_atom_lines = []
    motif_coords_list = []

    # Track which residue each atom belongs to (0-indexed)
    current_res_idx = 0
    last_res_id = None

    for i, line in enumerate(atom_lines):
        # Get residue identifier (chain + resnum)
        chain = line[21:22]
        res_num = int(line[22:26].strip())
        res_id = (chain, res_num)
        atom_name = line[12:16].strip()

        # Check if we moved to a new residue
        if res_id != last_res_id:
            if last_res_id is not None:
                current_res_idx += 1
            last_res_id = res_id

        # Check if this residue is in the motif AND it's a backbone atom
        if current_res_idx < len(res_mask) and res_mask[current_res_idx] and atom_name in backbone_atoms:
            motif_atom_lines.append(line)
            motif_coords_list.append(coords[i])

    motif_coords = np.array(motif_coords_list)

    # Find CA indices within motif atoms
    motif_ca_indices = []
    for i, line in enumerate(motif_atom_lines):
        atom_name = line[12:16].strip()
        if atom_name == 'CA':
            motif_ca_indices.append(i)
    motif_ca_indices = np.array(motif_ca_indices)

    return {
        'coords': motif_coords,
        'atom_lines': motif_atom_lines,
        'n_atoms': len(motif_coords),
        'n_residues': int(res_mask.sum()),
        'ca_indices': motif_ca_indices
    }


def kabsch_rmsd(P, Q):
    """
    Calculate RMSD between P and Q after optimal superposition using Kabsch algorithm.
    P, Q: (N, 3) arrays of coordinates
    Returns: RMSD value

    Standard Kabsch algorithm implementation.
    """
    # Center both structures
    centroid_P = P.mean(axis=0)
    centroid_Q = Q.mean(axis=0)

    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q

    # Compute covariance matrix
    C = P_centered.T @ Q_centered

    # SVD
    V, S, Wt = np.linalg.svd(C)

    # Determine if we need to correct for reflection
    d = np.sign(np.linalg.det(V @ Wt))

    # Optimal rotation matrix
    R = V @ np.diag([1, 1, d]) @ Wt

    # Apply rotation
    P_aligned = P_centered @ R + centroid_Q

    # Calculate RMSD
    diff = P_aligned - Q
    rmsd = np.sqrt((diff * diff).sum() / len(P))

    return rmsd


def calculate_rmsd_aligned(coords1, coords2, ca_indices1=None, ca_indices2=None):
    """
    Calculate RMSD between two sets of coordinates after alignment.
    If CA indices provided, use CA atoms for alignment and report both all-atom and CA-only RMSD.
    """
    if coords1.shape != coords2.shape:
        print(f"  ❌ Shape mismatch: {coords1.shape} vs {coords2.shape}")
        return None, None

    # Calculate all-atom RMSD after alignment
    rmsd_all = kabsch_rmsd(coords1, coords2)

    # If CA indices provided, also calculate CA-only RMSD
    if ca_indices1 is not None and ca_indices2 is not None:
        if len(ca_indices1) != len(ca_indices2):
            print(f"  ❌ CA count mismatch: {len(ca_indices1)} vs {len(ca_indices2)}")
            return None, None

        ca_coords1 = coords1[ca_indices1]
        ca_coords2 = coords2[ca_indices2]
        rmsd_ca = kabsch_rmsd(ca_coords1, ca_coords2)
    else:
        rmsd_ca = rmsd_all

    return rmsd_all, rmsd_ca


def save_motif_pdb(atom_lines, coords, output_file, chain_id='A'):
    """Save motif with all atoms using original PDB lines but updated coordinates."""
    with open(output_file, 'w') as f:
        for i, line in enumerate(atom_lines):
            # Update coordinates and chain ID in the line
            new_line = (line[:21] + chain_id + line[22:30] +
                       f"{coords[i][0]:8.3f}{coords[i][1]:8.3f}{coords[i][2]:8.3f}" +
                       line[54:])
            f.write(new_line + '\n')
        f.write("END\n")


def check_single_design(design_pdb, design_mask, native_data, output_dir):
    """Check a single design."""
    design_name = os.path.basename(design_pdb).replace('.pdb', '')
    print(f"\n{'='*80}")
    print(f"Checking: {design_name}")
    print(f"{'='*80}")

    # Extract motif from design
    print("\n1. Extracting motif from design...")
    design_data = extract_motif_coords(design_pdb, design_mask)
    if design_data is None:
        print("  ❌ Failed to extract motif from design")
        return None
    print(f"  ✓ Extracted {design_data['n_atoms']} atoms ({design_data['n_residues']} residues)")

    # Check lengths match
    print("\n2. Checking length consistency...")
    if design_data['n_atoms'] != native_data['n_atoms']:
        print(f"  ❌ Atom count mismatch!")
        print(f"     Design motif: {design_data['n_atoms']} atoms ({design_data['n_residues']} residues)")
        print(f"     Native motif: {native_data['n_atoms']} atoms ({native_data['n_residues']} residues)")
        return None
    print(f"  ✓ Atom counts match: {design_data['n_atoms']} atoms")

    # Align and calculate RMSD
    print("\n3. Aligning structures and calculating RMSD...")
    print(f"  Using {len(design_data['ca_indices'])} CA atoms for structure comparison...")
    rmsd, ca_rmsd = calculate_rmsd_aligned(
        design_data['coords'],
        native_data['coords'],
        design_data['ca_indices'],
        native_data['ca_indices']
    )
    if rmsd is None:
        return None
    print(f"  ✓ Backbone RMSD (after alignment): {rmsd:.3f} Å")
    print(f"  ✓ CA-only RMSD: {ca_rmsd:.3f} Å")

    # Interpretation
    print("\n4. RMSD Interpretation:")
    if rmsd < 1.0:
        print(f"  ✅ EXCELLENT (RMSD < 1.0 Å) - Motif is very well preserved")
    elif rmsd < 2.0:
        print(f"  ✅ GOOD (1.0 < RMSD < 2.0 Å) - Motif is reasonably preserved")
    elif rmsd < 3.0:
        print(f"  ⚠️  MARGINAL (2.0 < RMSD < 3.0 Å) - Motif has some distortion")
    elif rmsd < 5.0:
        print(f"  ⚠️  POOR (3.0 < RMSD < 5.0 Å) - Significant motif distortion")
    else:
        print(f"  ❌ FAILED (RMSD > 5.0 Å) - Motif is severely distorted")

    # Save design motif for visualization
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        design_motif_file = os.path.join(output_dir, f'{design_name}_motif_design.pdb')
        save_motif_pdb(design_data['atom_lines'], design_data['coords'], design_motif_file, chain_id='B')
        print(f"\n5. Saved design motif to: {design_motif_file}")

    return {
        'design': design_name,
        'rmsd': rmsd,
        'ca_rmsd': ca_rmsd,
        'n_atoms': design_data['n_atoms'],
        'n_residues': design_data['n_residues']
    }


def main():
    parser = argparse.ArgumentParser(description='Check motif extraction for ESMFold results')
    parser.add_argument('--result_dir', type=str, required=True,
                       help='Result directory (e.g., output/motif_ss/1ycr__motif_ss_20251119_155910_0)')
    parser.add_argument('--domain', type=str, required=True,
                       help='Domain name (e.g., 1ycr)')
    parser.add_argument('--esmfold_subdir', type=str, default='ESMfold_results_8',
                       help='ESMFold subdirectory name (default: ESMfold_results_8)')
    parser.add_argument('--max_designs', type=int, default=10,
                       help='Maximum number of designs to check (default: 10)')

    args = parser.parse_args()

    # Set up paths
    native_pdb = os.path.join(args.result_dir, 'native', f'{args.domain}_native_motif.pdb')
    native_mask = os.path.join(args.result_dir, 'motif_masks', f'{args.domain}_motif_native_mask.npy')
    design_dir = os.path.join(args.result_dir, args.esmfold_subdir, 'designs')
    design_mask = os.path.join(args.result_dir, 'motif_masks', f'{args.domain}_motif_ss_0_mask.npy')
    output_dir = os.path.join(args.result_dir, 'motif_check')

    # Check inputs exist
    assert os.path.exists(args.result_dir), f"Result directory not found: {args.result_dir}"
    assert os.path.exists(native_pdb), f"Native PDB not found: {native_pdb}"
    assert os.path.exists(native_mask), f"Native mask not found: {native_mask}"
    assert os.path.exists(design_dir), f"Design directory not found: {design_dir}"
    assert os.path.exists(design_mask), f"Design mask not found: {design_mask}"

    print("="*80)
    print("MOTIF EXTRACTION VERIFICATION (ESMFold Results)")
    print("="*80)
    print(f"Result directory: {args.result_dir}")
    print(f"Domain: {args.domain}")
    print(f"Native PDB: {native_pdb}")
    print(f"Native mask: {native_mask}")
    print(f"Design directory: {design_dir}")
    print(f"Design mask (shared): {design_mask}")
    print(f"Output directory: {output_dir}")

    # Extract native motif once (will be reused for all designs)
    print("\n" + "="*80)
    print("EXTRACTING NATIVE MOTIF")
    print("="*80)
    native_data = extract_motif_coords(native_pdb, native_mask)
    if native_data is None:
        print("❌ Failed to extract native motif")
        return
    print(f"✓ Native motif: {native_data['n_atoms']} atoms ({native_data['n_residues']} residues)")

    # Save native motif for visualization
    os.makedirs(output_dir, exist_ok=True)
    native_motif_file = os.path.join(output_dir, f'{args.domain}_native_motif_extracted.pdb')
    save_motif_pdb(native_data['atom_lines'], native_data['coords'], native_motif_file, chain_id='A')
    print(f"✓ Saved native motif to: {native_motif_file}")

    # Find all design PDB files
    design_files = sorted(glob(os.path.join(design_dir, '*.pdb')))

    if len(design_files) == 0:
        print(f"\n❌ No PDB files found in {design_dir}")
        return

    print(f"\n{'='*80}")
    print(f"CHECKING DESIGNS")
    print(f"{'='*80}")
    print(f"Found {len(design_files)} design PDB files")
    print(f"Checking first {min(args.max_designs, len(design_files))} designs...")

    # Check each design
    results = []
    for i, design_file in enumerate(design_files[:args.max_designs]):
        result = check_single_design(design_file, design_mask, native_data, output_dir)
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
    ca_rmsds = [r['ca_rmsd'] for r in results]
    print(f"\nChecked {len(results)} designs:")
    print(f"\nAll-atom RMSD (after alignment):")
    print(f"  Mean RMSD: {np.mean(rmsds):.3f} Å")
    print(f"  Median RMSD: {np.median(rmsds):.3f} Å")
    print(f"  Min RMSD: {np.min(rmsds):.3f} Å")
    print(f"  Max RMSD: {np.max(rmsds):.3f} Å")
    print(f"  Std RMSD: {np.std(rmsds):.3f} Å")
    print(f"\nCA-only RMSD:")
    print(f"  Mean CA-RMSD: {np.mean(ca_rmsds):.3f} Å")
    print(f"  Median CA-RMSD: {np.median(ca_rmsds):.3f} Å")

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
    summary_file = os.path.join(output_dir, 'motif_rmsd_summary.csv')
    with open(summary_file, 'w') as f:
        f.write('design,rmsd,ca_rmsd,n_atoms,n_residues\n')
        for r in results:
            f.write(f"{r['design']},{r['rmsd']:.3f},{r['ca_rmsd']:.3f},{r['n_atoms']},{r['n_residues']}\n")
    print(f"\n✓ Saved summary to: {summary_file}")

    print("\n" + "="*80)
    print("DIAGNOSIS")
    print("="*80)

    mean_rmsd = np.mean(rmsds)
    if mean_rmsd < 2.0:
        print("✅ Overall GOOD: Motif preservation is working well")
    elif mean_rmsd < 5.0:
        print("⚠️  Overall MARGINAL: Some issues with motif preservation")
        print("   Possible causes:")
        print("   - ESMFold may be relaxing the structure away from motif constraints")
        print("   - Initial backbone generation quality varies")
    else:
        print("❌ Overall FAILED: Serious issues detected")
        print("   Possible causes:")
        print("   - Mask file mismatch")
        print("   - Motif constraints not working during generation")
        print("   - Folding issues")

    print(f"\nYou can visualize motif alignment with PyMOL:")
    print(f"  pymol {native_motif_file} {output_dir}/*_motif_extracted.pdb")


if __name__ == '__main__':
    main()
