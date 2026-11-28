"""
Comprehensive summary of all domains by pLDDT and RMSD statistics.
"""
import os
import pandas as pd
import numpy as np
import glob

# Find all result directories
result_dirs = glob.glob('output/motif_ss/*__motif_ss_*')

print("="*80)
print("COMPREHENSIVE DOMAIN SUMMARY - pLDDT AND RMSD STATISTICS")
print("="*80)

all_data = []

for result_dir in sorted(result_dirs):
    folder_name = os.path.basename(result_dir)

    # Extract domain name
    domain = folder_name.split('__motif_ss_')[0]

    # Look for info_with_rmsd.csv
    info_csv = os.path.join(result_dir, 'ESMfold_results_8', 'info_with_rmsd.csv')

    if not os.path.exists(info_csv):
        continue

    try:
        df = pd.read_csv(info_csv)

        # Find pLDDT column
        plddt_col = None
        for col in ['pLDDT', 'plddt', 'mean_plddt', 'avg_plddt']:
            if col in df.columns:
                plddt_col = col
                break

        if plddt_col is None or 'rmsd' not in df.columns:
            continue

        df_clean = df.dropna(subset=[plddt_col, 'rmsd'])

        for idx, row in df_clean.iterrows():
            all_data.append({
                'domain': domain,
                'folder': folder_name,
                'design': row['domain'],
                'plddt': row[plddt_col],
                'rmsd': row['rmsd'],
                'ca_rmsd': row.get('ca_rmsd', row['rmsd'])
            })
    except Exception as e:
        print(f"Error reading {result_dir}: {e}")
        continue

# Create DataFrame
df_all = pd.DataFrame(all_data)

print(f"\nTotal designs: {len(df_all)}")
print(f"Total domains: {df_all['domain'].nunique()}")
print(f"Domains: {', '.join(sorted(df_all['domain'].unique()))}")

# Quality categories
def categorize_rmsd(rmsd):
    if rmsd < 1.0:
        return 'Excellent (<1.0Å)'
    elif rmsd < 2.0:
        return 'Good (1.0-2.0Å)'
    elif rmsd < 3.0:
        return 'Marginal (2.0-3.0Å)'
    elif rmsd < 5.0:
        return 'Poor (3.0-5.0Å)'
    else:
        return 'Failed (>5.0Å)'

df_all['rmsd_category'] = df_all['rmsd'].apply(categorize_rmsd)

# Summary by domain
print("\n" + "="*80)
print("STATISTICS BY DOMAIN")
print("="*80)

domain_stats = []

for domain in sorted(df_all['domain'].unique()):
    df_domain = df_all[df_all['domain'] == domain]

    n_designs = len(df_domain)
    n_folders = df_domain['folder'].nunique()

    # pLDDT statistics
    plddt_mean = df_domain['plddt'].mean()
    plddt_std = df_domain['plddt'].std()
    plddt_min = df_domain['plddt'].min()
    plddt_max = df_domain['plddt'].max()

    # RMSD statistics
    rmsd_mean = df_domain['rmsd'].mean()
    rmsd_std = df_domain['rmsd'].std()
    rmsd_min = df_domain['rmsd'].min()
    rmsd_max = df_domain['rmsd'].max()

    # Quality distribution
    excellent = (df_domain['rmsd'] < 1.0).sum()
    good = ((df_domain['rmsd'] >= 1.0) & (df_domain['rmsd'] < 2.0)).sum()
    marginal = ((df_domain['rmsd'] >= 2.0) & (df_domain['rmsd'] < 3.0)).sum()
    poor = ((df_domain['rmsd'] >= 3.0) & (df_domain['rmsd'] < 5.0)).sum()
    failed = (df_domain['rmsd'] >= 5.0).sum()

    excellent_pct = excellent / n_designs * 100
    good_pct = good / n_designs * 100
    success_rate = (excellent + good) / n_designs * 100

    # Best design
    best_idx = df_domain['rmsd'].idxmin()
    best_design = df_domain.loc[best_idx]

    domain_stats.append({
        'domain': domain,
        'n_folders': n_folders,
        'n_designs': n_designs,
        'plddt_mean': plddt_mean,
        'plddt_std': plddt_std,
        'plddt_min': plddt_min,
        'plddt_max': plddt_max,
        'rmsd_mean': rmsd_mean,
        'rmsd_std': rmsd_std,
        'rmsd_min': rmsd_min,
        'rmsd_max': rmsd_max,
        'excellent': excellent,
        'excellent_pct': excellent_pct,
        'good': good,
        'good_pct': good_pct,
        'marginal': marginal,
        'poor': poor,
        'failed': failed,
        'success_rate': success_rate,
        'best_design': best_design['design'],
        'best_plddt': best_design['plddt'],
        'best_rmsd': best_design['rmsd']
    })

    print(f"\n{'='*80}")
    print(f"DOMAIN: {domain.upper()}")
    print(f"{'='*80}")
    print(f"Folders: {n_folders}, Total designs: {n_designs}")
    print(f"\npLDDT: {plddt_mean:.2f} ± {plddt_std:.2f}")
    print(f"  Range: {plddt_min:.2f} - {plddt_max:.2f}")
    print(f"\nRMSD: {rmsd_mean:.3f} ± {rmsd_std:.3f} Å")
    print(f"  Range: {rmsd_min:.3f} - {rmsd_max:.3f} Å")
    print(f"\nQuality Distribution:")
    print(f"  Excellent (<1.0Å):    {excellent:4d} ({excellent_pct:5.1f}%)")
    print(f"  Good (1.0-2.0Å):      {good:4d} ({good_pct:5.1f}%)")
    print(f"  Marginal (2.0-3.0Å):  {marginal:4d} ({marginal/n_designs*100:5.1f}%)")
    print(f"  Poor (3.0-5.0Å):      {poor:4d} ({poor/n_designs*100:5.1f}%)")
    print(f"  Failed (>5.0Å):       {failed:4d} ({failed/n_designs*100:5.1f}%)")
    print(f"\n  Success Rate (RMSD<2.0Å): {success_rate:.1f}%")
    print(f"\nBest Design: {best_design['design']}")
    print(f"  pLDDT: {best_design['plddt']:.2f}, RMSD: {best_design['rmsd']:.3f} Å")

# Save domain statistics
df_domain_stats = pd.DataFrame(domain_stats)
output_csv = 'output/motif_ss/domain_summary_statistics.csv'
df_domain_stats.to_csv(output_csv, index=False)

print("\n" + "="*80)
print("DOMAIN RANKING")
print("="*80)

# Rank by success rate
print("\n1. BY SUCCESS RATE (RMSD < 2.0Å):")
df_sorted = df_domain_stats.sort_values('success_rate', ascending=False)
for idx, row in df_sorted.iterrows():
    print(f"  {row['domain']:10s}: {row['success_rate']:5.1f}% ({row['excellent']+row['good']:3d}/{row['n_designs']:3d} designs)")

# Rank by mean RMSD
print("\n2. BY MEAN RMSD (lower is better):")
df_sorted = df_domain_stats.sort_values('rmsd_mean')
for idx, row in df_sorted.iterrows():
    print(f"  {row['domain']:10s}: {row['rmsd_mean']:.3f} ± {row['rmsd_std']:.3f} Å")

# Rank by mean pLDDT
print("\n3. BY MEAN pLDDT (higher is better):")
df_sorted = df_domain_stats.sort_values('plddt_mean', ascending=False)
for idx, row in df_sorted.iterrows():
    print(f"  {row['domain']:10s}: {row['plddt_mean']:.2f} ± {row['plddt_std']:.2f}")

# Rank by best RMSD
print("\n4. BY BEST RMSD ACHIEVED:")
df_sorted = df_domain_stats.sort_values('rmsd_min')
for idx, row in df_sorted.iterrows():
    print(f"  {row['domain']:10s}: {row['rmsd_min']:.3f} Å ({row['best_design']})")

# Overall statistics
print("\n" + "="*80)
print("OVERALL STATISTICS (ALL DOMAINS)")
print("="*80)

print(f"\nTotal designs: {len(df_all)}")
print(f"Total domains: {df_all['domain'].nunique()}")

print(f"\npLDDT: {df_all['plddt'].mean():.2f} ± {df_all['plddt'].std():.2f}")
print(f"  Range: {df_all['plddt'].min():.2f} - {df_all['plddt'].max():.2f}")

print(f"\nRMSD: {df_all['rmsd'].mean():.3f} ± {df_all['rmsd'].std():.3f} Å")
print(f"  Range: {df_all['rmsd'].min():.3f} - {df_all['rmsd'].max():.3f} Å")

print(f"\nQuality Distribution:")
for category in ['Excellent (<1.0Å)', 'Good (1.0-2.0Å)', 'Marginal (2.0-3.0Å)',
                 'Poor (3.0-5.0Å)', 'Failed (>5.0Å)']:
    count = (df_all['rmsd_category'] == category).sum()
    pct = count / len(df_all) * 100
    print(f"  {category:22s}: {count:4d} ({pct:5.1f}%)")

overall_success = ((df_all['rmsd'] < 2.0).sum() / len(df_all) * 100)
print(f"\nOverall Success Rate (RMSD<2.0Å): {overall_success:.1f}%")

print(f"\n✓ Detailed statistics saved to: {output_csv}")

# Save full data
full_csv = 'output/motif_ss/all_designs_summary.csv'
df_all.to_csv(full_csv, index=False)
print(f"✓ Full design data saved to: {full_csv}")

# Create summary table for easy viewing
print("\n" + "="*80)
print("SUMMARY TABLE")
print("="*80)

summary_table = df_domain_stats[['domain', 'n_designs', 'plddt_mean', 'rmsd_mean',
                                   'excellent_pct', 'success_rate', 'rmsd_min']].copy()
summary_table.columns = ['Domain', 'N', 'pLDDT (mean)', 'RMSD (mean)',
                         'Excellent %', 'Success %', 'Best RMSD']
summary_table = summary_table.sort_values('Success %', ascending=False)

print("\n" + summary_table.to_string(index=False))

print("\n" + "="*80)
print("RECOMMENDATIONS")
print("="*80)

# Find best domain
best_domain = df_domain_stats.loc[df_domain_stats['success_rate'].idxmax()]
print(f"\n1. BEST OVERALL DOMAIN: {best_domain['domain'].upper()}")
print(f"   - Success rate: {best_domain['success_rate']:.1f}%")
print(f"   - Mean RMSD: {best_domain['rmsd_mean']:.3f} Å")
print(f"   - {best_domain['excellent']} excellent designs (<1.0Å)")

# Find most challenging domain
worst_domain = df_domain_stats.loc[df_domain_stats['success_rate'].idxmin()]
print(f"\n2. MOST CHALLENGING DOMAIN: {worst_domain['domain'].upper()}")
print(f"   - Success rate: {worst_domain['success_rate']:.1f}%")
print(f"   - Mean RMSD: {worst_domain['rmsd_mean']:.3f} Å")
print(f"   - May need different design strategies")

# High quality domains
high_quality = df_domain_stats[df_domain_stats['success_rate'] > 50]
if len(high_quality) > 0:
    print(f"\n3. HIGH QUALITY DOMAINS (>50% success):")
    for idx, row in high_quality.sort_values('success_rate', ascending=False).iterrows():
        print(f"   - {row['domain']:10s}: {row['success_rate']:5.1f}% success, " +
              f"{row['rmsd_mean']:.3f} Å avg RMSD")

print("\n✓ Done!")
