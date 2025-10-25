import os
import json
from scipy.stats import ttest_rel
import warnings

warnings.filterwarnings("ignore")


def generate_report(stats_file):
    if not os.path.exists(stats_file):
        return

    with open(stats_file, "r") as f:
        stats = json.load(f)
    models = list(stats.keys())
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            model_a, model_b = models[i], models[j]
            stat_len = min(len(stats[model_a]), len(stats[model_b]))
            if stat_len > 0:
                print(f'"{model_a}" vs "{model_b}":')
                ttest = ttest_rel(stats[model_a][:stat_len], stats[model_b][:stat_len])
                print(f"Statistic: {ttest.statistic:.3f}, p-value: {ttest.pvalue:.3f}")


generate_report("stats.json")
