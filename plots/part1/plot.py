import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_part1():
    df1 = pd.read_csv("./bm25_record.csv", sep=r"\s+")
    df2 = pd.read_csv("./miniLM_record.csv", sep=r"\s+")
    df3 = pd.read_csv("./uaeLM_record.csv", sep=r"\s+")

    bm25_r1 = (df1["Recall@1"] == 1).mean() * 100
    bm25_r5 = (df1["Recall@5"] == 1).mean() * 100

    minilm_r1 = (df2["Recall@1"] == 1).mean() * 100
    minilm_r5 = (df2["Recall@5"] == 1).mean() * 100

    uae_r1 = (df3["Recall@1"] == 1).mean() * 100
    uae_r5 = (df3["Recall@5"] == 1).mean() * 100

    labels = ["Recall@1", "Recall@5"]
    bm25_values = [bm25_r1, bm25_r5]
    minilm_values = [minilm_r1, minilm_r5]
    uae_values = [uae_r1, uae_r5]

    x = np.arange(len(labels))
    width = 0.20

    plt.figure()
    plt.bar(x - width, bm25_values, width, label="BM25")
    plt.bar(x, minilm_values, width, label="MiniLM")
    plt.bar(x + width, uae_values, width, label="UAELM")
    plt.xticks(x, labels)
    plt.ylabel("Percentage (%)")
    plt.title("Recall Comparison")
    plt.legend()
    plt.savefig("./accuracy.png")
    plt.show()

def main():
    plot_part1()

if __name__ == "__main__":
    main()