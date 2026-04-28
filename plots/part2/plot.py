import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def plot_attention_score_without_bin():
    df = pd.read_csv("part2_result.csv")

    positions = sorted(df["gold_position"].unique())
    grouped = df.groupby("gold_position")["gold_score"]
    mean = grouped.mean()
    std = grouped.std()
    count = grouped.count()

    mean_values = [mean[p] for p in positions]
    std_values = [std[p] for p in positions]
    count_values = [count[p] for p in positions]

    errors = np.array(std_values) / np.sqrt(count_values)

    plt.figure()
    plt.errorbar(
        positions,
        mean_values,
        yerr=errors,
        fmt='.-',
        capsize=3
    )

    plt.xlabel("Gold Tool Position")
    plt.ylabel("Mean Attention Score")
    plt.title("Gold Position vs Mean Attention Score (with Error Bars After Processing 5000 Queries)", wrap=True)
    plt.grid(True)

    plt.savefig("gold_attention_plot.png")
    plt.close()

def plot_attention_rank():
    df = pd.read_csv("part2_result.csv")
    df = df[df["gold_position"] > 0]

    mean_rank = df.groupby("gold_position")["gold_rank"].mean()
    positions = sorted(df["gold_position"].unique())
    mean_values = [mean_rank[p] for p in positions]

    plt.figure(figsize=(8, 5))

    plt.plot(
        positions,
        mean_values,
        '.-' 
    )

    plt.xlabel("Gold Position")
    plt.ylabel("Mean Gold Rank")
    plt.title("Gold Position vs Mean Gold Rank")
    plt.grid(True)

    plt.savefig("position_vs_mean_rank.png")
    plt.close()

def main():
    plot_attention_score_without_bin()
    plot_attention_rank()

if __name__ == "__main__":
    main()