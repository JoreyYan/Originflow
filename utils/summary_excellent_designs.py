"""
Summary with stricter "Excellent" criteria: RMSD < 1.0Å AND pLDDT > 70
"""
import os
import pandas as pd
import numpy as np
import glob

# Find all result directories
result_dirs = glob.glob('output/motif_ss/*__motif_ss_*')

print("="*80)
print("DOMAIN SUMMARY - EXCELLENT DESIGNS (RMSD<1.0Å AND pLDDT>70)")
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

# Define quality categories
def categorize_quality(row):
    if row['rmsd'] < 1.0 and row['plddt'] > 70:
        return 'Excellent (RMSD<1Å & pLDDT>70)'
    elif row['rmsd'] < 2.0 and row['plddt'] > 70:
        return 'Good (RMSD<2Å & pLDDT>70)'
    elif row['rmsd'] < 1.0:
        return 'Low RMSD only (RMSD<1Å but pLDDT≤70)'
    elif row['plddt'] > 70:
        return 'High pLDDT only (pLDDT>70 but RMSD≥1Å)'
    else:
        return 'Moderate/Poor'

df_all['quality_category'] = df_all.apply(categorize_quality, axis=1)

# Summary by domain
print("\n" + "="*80)
print("STATISTICS BY DOMAIN")
print("="*80)

domain_stats = []

for domain in sorted(df_all['domain'].unique()):
    df_domain = df_all[df_all['domain'] == domain]

    n_designs = len(df_domain)
    n_folders = df_domain['folder'].nunique()

    # Excellent: RMSD < 1.0 AND pLDDT > 70
    excellent = df_domain[(df_domain['rmsd'] < 1.0) & (df_domain['plddt'] > 70)]
    n_excellent = len(excellent)
    excellent_pct = n_excellent / n_designs * 100

    # Good: RMSD < 2.0 AND pLDDT > 70
    good = df_domain[(df_domain['rmsd'] < 2.0) & (df_domain['plddt'] > 70)]
    n_good = len(good) - n_excellent  # Subtract excellent to avoid double counting
    good_pct = n_good / n_designs * 100

    # Low RMSD only
    low_rmsd_only = df_domain[(df_domain['rmsd'] < 1.0) & (df_domain['plddt'] <= 70)]
    n_low_rmsd_only = len(low_rmsd_only)
    low_rmsd_only_pct = n_low_rmsd_only / n_designs * 100

    # High pLDDT only
    high_plddt_only = df_domain[(df_domain['plddt'] > 70) & (df_domain['rmsd'] >= 1.0)]
    n_high_plddt_only = len(high_plddt_only)
    high_plddt_only_pct = n_high_plddt_only / n_designs * 100

    # Moderate/Poor
    n_moderate = n_designs - n_excellent - n_good - n_low_rmsd_only - n_high_plddt_only
    moderate_pct = n_moderate / n_designs * 100

    # Combined success rate (RMSD<2 AND pLDDT>70)
    success_rate = (n_excellent + n_good) / n_designs * 100

    # Best excellent design
    if len(excellent) > 0:
        best_idx = excellent['rmsd'].idxmin()
        best_design = excellent.loc[best_idx]
        best_name = best_design['design']
        best_plddt = best_design['plddt']
        best_rmsd = best_design['rmsd']
    else:
        best_name = "N/A"
        best_plddt = 0
        best_rmsd = 999

    # Statistics for excellent designs only
    if len(excellent) > 0:
        excellent_plddt_mean = excellent['plddt'].mean()
        excellent_rmsd_mean = excellent['rmsd'].mean()
    else:
        excellent_plddt_mean = 0
        excellent_rmsd_mean = 0

    domain_stats.append({
        'domain': domain,
        'n_folders': n_folders,
        'n_designs': n_designs,
        'excellent': n_excellent,
        'excellent_pct': excellent_pct,
        'good': n_good,
        'good_pct': good_pct,
        'low_rmsd_only': n_low_rmsd_only,
        'low_rmsd_only_pct': low_rmsd_only_pct,
        'high_plddt_only': n_high_plddt_only,
        'high_plddt_only_pct': high_plddt_only_pct,
        'moderate': n_moderate,
        'moderate_pct': moderate_pct,
        'success_rate': success_rate,
        'best_design': best_name,
        'best_plddt': best_plddt,
        'best_rmsd': best_rmsd,
        'excellent_plddt_mean': excellent_plddt_mean,
        'excellent_rmsd_mean': excellent_rmsd_mean
    })

    print(f"\n{'='*80}")
    print(f"DOMAIN: {domain.upper()}")
    print(f"{'='*80}")
    print(f"Folders: {n_folders}, Total designs: {n_designs}")
    print(f"\nQuality Distribution:")
    print(f"  ⭐ Excellent (RMSD<1Å & pLDDT>70):       {n_excellent:4d} ({excellent_pct:5.1f}%)")
    print(f"  ✓  Good (RMSD<2Å & pLDDT>70):           {n_good:4d} ({good_pct:5.1f}%)")
    print(f"  📐 Low RMSD only (RMSD<1Å, pLDDT≤70):   {n_low_rmsd_only:4d} ({low_rmsd_only_pct:5.1f}%)")
    print(f"  📊 High pLDDT only (pLDDT>70, RMSD≥1Å): {n_high_plddt_only:4d} ({high_plddt_only_pct:5.1f}%)")
    print(f"  ○  Moderate/Poor:                       {n_moderate:4d} ({moderate_pct:5.1f}%)")
    print(f"\n  Combined Success Rate (RMSD<2Å & pLDDT>70): {success_rate:.1f}%")

    if len(excellent) > 0:
        print(f"\nExcellent Designs Statistics:")
        print(f"  pLDDT: {excellent_plddt_mean:.2f} ± {excellent['plddt'].std():.2f}")
        print(f"  RMSD:  {excellent_rmsd_mean:.3f} ± {excellent['rmsd'].std():.3f} Å")
        print(f"\n  Best Excellent Design: {best_name}")
        print(f"    pLDDT: {best_plddt:.2f}, RMSD: {best_rmsd:.3f} Å")
    else:
        print(f"\n  ⚠️  No excellent designs found!")

# Create DataFrame
df_domain_stats = pd.DataFrame(domain_stats)

# Save statistics
output_csv = 'output/motif_ss/excellent_designs_summary.csv'
df_domain_stats.to_csv(output_csv, index=False)

print("\n" + "="*80)
print("DOMAIN RANKING BY EXCELLENT DESIGNS")
print("="*80)

df_sorted = df_domain_stats.sort_values('excellent_pct', ascending=False)
for idx, row in df_sorted.iterrows():
    print(f"  {row['domain']:10s}: {row['excellent_pct']:5.1f}% ({row['excellent']:3d}/{row['n_designs']:3d} designs)")

print("\n" + "="*80)
print("DOMAIN RANKING BY COMBINED SUCCESS (RMSD<2Å & pLDDT>70)")
print("="*80)

df_sorted = df_domain_stats.sort_values('success_rate', ascending=False)
for idx, row in df_sorted.iterrows():
    success_count = row['excellent'] + row['good']
    print(f"  {row['domain']:10s}: {row['success_rate']:5.1f}% ({success_count:3d}/{row['n_designs']:3d} designs)")

# Overall statistics
print("\n" + "="*80)
print("OVERALL STATISTICS (ALL DOMAINS)")
print("="*80)

excellent_all = df_all[(df_all['rmsd'] < 1.0) & (df_all['plddt'] > 70)]
good_all = df_all[(df_all['rmsd'] < 2.0) & (df_all['plddt'] > 70)]
low_rmsd_only_all = df_all[(df_all['rmsd'] < 1.0) & (df_all['plddt'] <= 70)]
high_plddt_only_all = df_all[(df_all['plddt'] > 70) & (df_all['rmsd'] >= 1.0)]

n_excellent_all = len(excellent_all)
n_good_all = len(good_all) - n_excellent_all
n_low_rmsd_only_all = len(low_rmsd_only_all)
n_high_plddt_only_all = len(high_plddt_only_all)
n_moderate_all = len(df_all) - n_excellent_all - n_good_all - n_low_rmsd_only_all - n_high_plddt_only_all

print(f"\nTotal designs: {len(df_all)}")
print(f"\nQuality Distribution:")
print(f"  ⭐ Excellent (RMSD<1Å & pLDDT>70):       {n_excellent_all:4d} ({n_excellent_all/len(df_all)*100:5.1f}%)")
print(f"  ✓  Good (RMSD<2Å & pLDDT>70):           {n_good_all:4d} ({n_good_all/len(df_all)*100:5.1f}%)")
print(f"  📐 Low RMSD only (RMSD<1Å, pLDDT≤70):   {n_low_rmsd_only_all:4d} ({n_low_rmsd_only_all/len(df_all)*100:5.1f}%)")
print(f"  📊 High pLDDT only (pLDDT>70, RMSD≥1Å): {n_high_plddt_only_all:4d} ({n_high_plddt_only_all/len(df_all)*100:5.1f}%)")
print(f"  ○  Moderate/Poor:                       {n_moderate_all:4d} ({n_moderate_all/len(df_all)*100:5.1f}%)")

overall_success = (n_excellent_all + n_good_all) / len(df_all) * 100
print(f"\nOverall Combined Success Rate (RMSD<2Å & pLDDT>70): {overall_success:.1f}%")

if len(excellent_all) > 0:
    print(f"\nStatistics for ALL Excellent Designs:")
    print(f"  pLDDT: {excellent_all['plddt'].mean():.2f} ± {excellent_all['plddt'].std():.2f}")
    print(f"  RMSD:  {excellent_all['rmsd'].mean():.3f} ± {excellent_all['rmsd'].std():.3f} Å")

# Create summary table
print("\n" + "="*80)
print("SUMMARY TABLE")
print("="*80)

summary_table = df_domain_stats[['domain', 'n_designs', 'excellent', 'excellent_pct',
                                   'success_rate', 'best_rmsd']].copy()
summary_table.columns = ['Domain', 'Total', 'Excellent', 'Excellent %',
                         'Success %', 'Best RMSD']
summary_table = summary_table.sort_values('Excellent %', ascending=False)

print("\n" + summary_table.to_string(index=False))

# List all excellent designs
print("\n" + "="*80)
print("ALL EXCELLENT DESIGNS (RMSD<1Å & pLDDT>70)")
print("="*80)

excellent_all_sorted = excellent_all.sort_values('rmsd')
print(f"\nTotal: {len(excellent_all_sorted)} designs")

for domain in sorted(df_all['domain'].unique()):
    domain_excellent = excellent_all_sorted[excellent_all_sorted['domain'] == domain]
    if len(domain_excellent) > 0:
        print(f"\n{domain.upper()} ({len(domain_excellent)} designs):")
        for idx, row in domain_excellent.head(10).iterrows():  # Show top 10 per domain
            print(f"  {row['design']:25s}  pLDDT: {row['plddt']:5.2f}  RMSD: {row['rmsd']:.3f} Å")
        if len(domain_excellent) > 10:
            print(f"  ... and {len(domain_excellent)-10} more")

# Save all excellent designs
excellent_csv = 'output/motif_ss/all_excellent_designs.csv'
excellent_all_sorted.to_csv(excellent_csv, index=False)

print(f"\n✓ Summary saved to: {output_csv}")
print(f"✓ All excellent designs saved to: {excellent_csv}")

print("\n" + "="*80)
print("KEY INSIGHTS")
print("="*80)

# Best domain
best_domain = df_domain_stats.loc[df_domain_stats['excellent_pct'].idxmax()]
print(f"\n1. HIGHEST EXCELLENT RATE: {best_domain['domain'].upper()}")
print(f"   - {best_domain['excellent_pct']:.1f}% excellent designs")
print(f"   - {best_domain['excellent']} out of {best_domain['n_designs']} designs")

# Domain with most excellent designs
most_excellent = df_domain_stats.loc[df_domain_stats['excellent'].idxmax()]
if most_excellent['domain'] != best_domain['domain']:
    print(f"\n2. MOST EXCELLENT DESIGNS: {most_excellent['domain'].upper()}")
    print(f"   - {most_excellent['excellent']} excellent designs")

# Challenging insights
print(f"\n3. DESIGN CHALLENGES:")
for idx, row in df_domain_stats.iterrows():
    if row['low_rmsd_only'] > row['excellent']:
        print(f"   - {row['domain']:10s}: {row['low_rmsd_only']} designs with good RMSD but low pLDDT")
    if row['high_plddt_only'] > row['excellent']:
        print(f"   - {row['domain']:10s}: {row['high_plddt_only']} designs with high pLDDT but poor RMSD")

print("\n✓ Done!")
