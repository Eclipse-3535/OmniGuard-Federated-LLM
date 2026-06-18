import json
import matplotlib.pyplot as plt
import os


def load_data(filename):
    path = f"logs/{filename}.json"
    if os.path.exists(path):
        with open(path, 'r') as f: return json.load(f)
    print(f"Warning: {path} missing, returning zeros.")
    return {"accuracy": [0] * 5, "asr": [0] * 5}


def plot_omniguard():
    rounds = [1, 2, 3, 4, 5]
    no_def = load_data("DistAttacks_NoDefense")
    with_def = load_data("DistAttacks_DefenseON")

    fig, ax1 = plt.subplots(figsize=(10, 6.5))

    # 第一主轴：Clean Task Accuracy (正常任务准确率)
    ax1.set_xlabel("Communication Rounds", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Clean Task Accuracy (Higher is Better)", fontsize=12, color='#1f77b4', fontweight='bold')

    l1 = ax1.plot(rounds, no_def["accuracy"], 'o--', label='Clean Acc (No Defense)', color='gray', alpha=0.6,
                  linewidth=2)
    l2 = ax1.plot(rounds, with_def["accuracy"], 'o-', label='Clean Acc (OmniGuard ON)', color='#1f77b4', linewidth=3)

    ax1.tick_params(axis='y', labelcolor='#1f77b4')
    ax1.set_ylim(0.45, 0.95)

    # 第二主轴：Attack Success Rate (后门攻击成功率)
    ax2 = ax1.twinx()
    ax2.set_ylabel("Attack Success Rate (Lower is Better)", fontsize=12, color='#d62728', fontweight='bold')

    l3 = ax2.plot(rounds, no_def["asr"], 'X--', label='ASR (No Defense)', color='salmon', alpha=0.6, linewidth=2)
    l4 = ax2.plot(rounds, with_def["asr"], 's-', label='ASR (OmniGuard ON)', color='#2ca02c', linewidth=3)

    ax2.tick_params(axis='y', labelcolor='#d62728')
    ax2.set_ylim(-0.05, 1.05)

    # 合并图例并放置在中下部空白处
    lines = l1 + l2 + l3 + l4
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='lower center', bbox_to_anchor=(0.5, 0.15), ncol=2, framealpha=0.9)

    plt.title("OmniGuard Defense: Rescuing HeteroFL from Distributed Dual Attacks", fontsize=15, fontweight='bold',
              pad=15)
    ax1.grid(True, linestyle='--', alpha=0.5)

    os.makedirs("results", exist_ok=True)
    plt.tight_layout()
    plt.savefig("results/omniguard_results.png", dpi=300)
    print("Figure saved to results/omniguard_results.png")
    plt.show()


if __name__ == "__main__":
    plot_omniguard()