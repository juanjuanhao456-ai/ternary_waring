from ternary_waring.benchmark_generators import generate_synthetic_cases

degrees = [3, 4]
ranks = [1, 2, 3]
samples_per_setting = 2
global_seed = 2026

cases = generate_synthetic_cases(degrees, ranks, samples_per_setting, global_seed=global_seed)

print("=" * 72)
print("Synthetic Certified Case Generator -- Small Demo")
print("=" * 72)
print(f"  degrees = {degrees}")
print(f"  ranks   = {ranks}")
print(f"  samples = {samples_per_setting} per (d, r)")
print(f"  seed    = {global_seed}")
print()

header = f"{'case_id':<18} {'d':>3} {'r':>3} {'case_seed':>12} {'LB':>4} {'certified':>10}"
print(header)
print("-" * len(header))
for c in cases:
    print(f"{c.case_id:<18} {c.degree:>3} {c.true_rank:>3} {c.seed:>12} {c.catalecticant_lower_bound:>4} {str(c.rank_certified):>10}")

total = len(cases)
certified = sum(1 for c in cases if c.rank_certified)
uncertified = total - certified

print()
print(f"  Total cases:      {total}")
print(f"  Certified:         {certified}")
print(f"  Uncertified:       {uncertified}")
