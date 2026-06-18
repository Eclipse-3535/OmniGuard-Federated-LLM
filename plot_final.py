import json
import matplotlib.pyplot as plt
import os


def load_acc(filename):
    path = f"logs/{filename}.json"
    if os.path.exists(path):
        with open(path, 'r') as f: return json.load(f)["accuracy"]
    return [0] * 5


def plot_hetero_security():
    rounds = [1, 2, 3, 4, 5]
    plt.figure(figsize=(9, 6))

    plt.plot(rounds, load_acc("E1_Hetero_Clean"), 'o-', label='E1: HeteroFL Clean (SVD)', color='#1f77b4', linewidth=2)
    plt.plot(rounds, load_acc("E2_Hetero_Attack"), 'X--', label='E2: High-Rank Hijack Attack', color='#d62728',
             linewidth=2)
    plt.plot(rounds, load_acc("E3_Hetero_Defense"), 's-', label='E3: SVD-Robust Defense', color='#2ca02c', linewidth=2)

    plt.xlabel("Communication Rounds", fontsize=12)
    plt.ylabel("Test Accuracy", fontsize=12)
    plt.title("Final Project: Secure SVD Aggregation in Heterogeneous PEFT", fontsize=14, fontweight='bold')

    plt.ylim(0.45, 0.95)
    plt.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
    plt.text(1.5, 0.51, "Random Guessing (50%)", color='gray', fontsize=10)

    plt.legend(loc='center right')
    plt.grid(True, linestyle='--', alpha=0.6)

    os.makedirs("results", exist_ok=True)
    plt.tight_layout()
    plt.savefig("results/final_hetero_security.png", dpi=300)
    print("Figure saved to results/final_hetero_security.png")
    plt.show()


if __name__ == "__main__":
    plot_hetero_security()