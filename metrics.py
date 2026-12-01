import matplotlib.pyplot as plt
import numpy as np

class MetricsTracker:
    """
    Tracks and plots performance metrics for training and evaluation benchmarks.
    """
    def __init__(self):
        self.rewards = []
        self.avg_queues = []
        self.cars_cleared = []
        self.avg_wait_times = []

    def add_episode(self, reward, avg_queue, cleared, avg_wait):
        self.rewards.append(reward)
        self.avg_queues.append(avg_queue)
        self.cars_cleared.append(cleared)
        self.avg_wait_times.append(avg_wait)

    def plot_training(self, save_path="training_results.png"):
        episodes = np.arange(1, len(self.rewards) + 1)
        
        # Calculate 100-episode moving averages
        window = 100
        moving_reward = [
            np.mean(self.rewards[max(0, i - window + 1):i + 1]) for i in range(len(self.rewards))
        ]
        moving_wait = [
            np.mean(self.avg_wait_times[max(0, i - window + 1):i + 1]) for i in range(len(self.avg_wait_times))
        ]

        fig, axs = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle("Adaptive Traffic Signal RL Agent - Training Metrics", fontsize=16, fontweight="bold")

        # Plot 1: Episode Reward & Moving Average
        axs[0, 0].plot(episodes, self.rewards, alpha=0.3, color="gray", label="Episode Reward")
        axs[0, 0].plot(episodes, moving_reward, color="#1f77b4", linewidth=2, label="100-Ep Moving Avg")
        axs[0, 0].set_title("Total Episode Reward")
        axs[0, 0].set_xlabel("Episode")
        axs[0, 0].set_ylabel("Reward")
        axs[0, 0].legend()
        axs[0, 0].grid(True, alpha=0.5)

        # Plot 2: Average Waiting Time (sec/car)
        axs[0, 1].plot(episodes, self.avg_wait_times, alpha=0.3, color="orange", label="Ep Wait Time")
        axs[0, 1].plot(episodes, moving_wait, color="#d62728", linewidth=2, label="100-Ep Moving Avg")
        axs[0, 1].set_title("Average Vehicle Waiting Time (sec)")
        axs[0, 1].set_xlabel("Episode")
        axs[0, 1].set_ylabel("Seconds / Vehicle")
        axs[0, 1].legend()
        axs[0, 1].grid(True, alpha=0.5)

        # Plot 3: Average Queue Length
        axs[1, 0].plot(episodes, self.avg_queues, color="#2ca02c", linewidth=1.5)
        axs[1, 0].set_title("Average Queue Length (Vehicles)")
        axs[1, 0].set_xlabel("Episode")
        axs[1, 0].set_ylabel("Queue Length")
        axs[1, 0].grid(True, alpha=0.5)

        # Plot 4: Cars Cleared (Throughput)
        axs[1, 1].plot(episodes, self.cars_cleared, color="#9467bd", linewidth=1.5)
        axs[1, 1].set_title("Total Cars Cleared (Throughput)")
        axs[1, 1].set_xlabel("Episode")
        axs[1, 1].set_ylabel("Vehicles Cleared")
        axs[1, 1].grid(True, alpha=0.5)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Saved training plot to {save_path}")

def plot_benchmark_comparison(ai_metrics, baseline_metrics, save_path="benchmark_comparison.png"):
    """
    Plots side-by-side comparison between AI Agent and Fixed-Timer Baseline.
    """
    categories = ['Avg Wait Time (sec)', 'Avg Queue Length', 'Throughput (Cars)']
    ai_vals = [ai_metrics['avg_wait'], ai_metrics['avg_queue'], ai_metrics['cars_cleared']]
    base_vals = [baseline_metrics['avg_wait'], baseline_metrics['avg_queue'], baseline_metrics['cars_cleared']]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, base_vals, width, label='Fixed 30-sec Timer', color='#e74c3c')
    rects2 = ax.bar(x + width/2, ai_vals, width, label='Adaptive RL Agent', color='#2ecc71')

    ax.set_ylabel('Metric Value')
    ax.set_title('AI Traffic Controller vs Fixed-Timer Baseline', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, axis='y', linestyle='--', alpha=0.7)

    # Label values on top of bars
    for bar in rects1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')
    for bar in rects2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved benchmark comparison plot to {save_path}")

def plot_congestion_heatmap_and_analytics(base_info, ai_info, save_path="rl_effectiveness_report.png"):
    """
    Generates Traffic Congestion Heatmaps and Timeline Analytics proving RL Effectiveness.
    """
    if 'queue_history' not in base_info or 'queue_history' not in ai_info:
        print("Skipping heatmap: queue_history not present in info dict.")
        return

    # Convert queue histories to 2D numpy matrices: Shape (4 directions, time_steps)
    dirs = ['N', 'S', 'E', 'W']
    base_matrix = np.array([base_info['queue_history'][d] for d in dirs])
    ai_matrix = np.array([ai_info['queue_history'][d] for d in dirs])

    max_queue_val = max(np.max(base_matrix), np.max(ai_matrix))

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Visual Effectiveness Analysis: Fixed-Timer Baseline vs Adaptive RL Agent", fontsize=16, fontweight="bold")

    # 1. Heatmap: Fixed 30-sec Timer Baseline
    ax1 = plt.subplot(2, 2, 1)
    im1 = ax1.imshow(base_matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=max_queue_val, interpolation='nearest')
    ax1.set_yticks(range(4))
    ax1.set_yticklabels(['North', 'South', 'East', 'West'], fontweight='bold')
    ax1.set_title("Fixed 30-sec Timer: Directional Congestion Heatmap", fontweight='bold', color='#c0392b')
    ax1.set_xlabel("Simulation Second (0 - 600s)")
    plt.colorbar(im1, ax=ax1, label="Vehicles Queued")

    # 2. Heatmap: Adaptive RL Agent
    ax2 = plt.subplot(2, 2, 2)
    im2 = ax2.imshow(ai_matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=max_queue_val, interpolation='nearest')
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(['North', 'South', 'East', 'West'], fontweight='bold')
    ax2.set_title("Adaptive RL Agent: Directional Congestion Heatmap", fontweight='bold', color='#27ae60')
    ax2.set_xlabel("Simulation Second (0 - 600s)")
    plt.colorbar(im2, ax=ax2, label="Vehicles Queued")

    # 3. Total Queue Length Timeline
    base_total_q = np.sum(base_matrix, axis=0)
    ai_total_q = np.sum(ai_matrix, axis=0)
    steps = np.arange(len(base_total_q))

    ax3 = plt.subplot(2, 2, 3)
    ax3.plot(steps, base_total_q, label="Fixed 30-sec Timer", color="#e74c3c", linewidth=1.5, alpha=0.85)
    ax3.plot(steps, ai_total_q, label="Adaptive RL Agent", color="#2ecc71", linewidth=2.0)
    ax3.set_title("Total Active Intersection Queue over Time", fontweight='bold')
    ax3.set_xlabel("Simulation Second (s)")
    ax3.set_ylabel("Total Vehicles Waiting")
    ax3.legend()
    ax3.grid(True, linestyle="--", alpha=0.6)

    # 4. Cumulative Delay Growth (Vehicle-Seconds Wasted)
    base_cum_delay = base_info.get('cum_delay_history', np.cumsum(base_total_q))
    ai_cum_delay = ai_info.get('cum_delay_history', np.cumsum(ai_total_q))

    ax4 = plt.subplot(2, 2, 4)
    ax4.plot(steps, base_cum_delay, label="Fixed 30-sec Timer", color="#e74c3c", linewidth=2.0)
    ax4.plot(steps, ai_cum_delay, label="Adaptive RL Agent", color="#2ecc71", linewidth=2.5)
    ax4.set_title("Cumulative Vehicle Delay Wasted (Vehicle-Seconds)", fontweight='bold')
    ax4.set_xlabel("Simulation Second (s)")
    ax4.set_ylabel("Wasted Vehicle-Seconds")
    ax4.legend()
    ax4.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved Traffic Effectiveness Heatmap & Report to {save_path}")

def plot_generalization_results(all_results, save_path="generalization_report.png"):
    """
    Generates a comprehensive multi-panel chart for the generalization test.
    Shows Wait Time, Average Queue Length, Throughput, and Wait Time Improvement across all unseen scenarios.
    """
    scenario_names = [r["scenario"].strip() for r in all_results]
    base_waits   = [r["base_wait"]    for r in all_results]
    ai_waits     = [r["ai_wait"]      for r in all_results]
    base_queues  = [r["base_queue"]   for r in all_results]
    ai_queues    = [r["ai_queue"]     for r in all_results]
    base_cleared = [r["base_cleared"] for r in all_results]
    ai_cleared   = [r["ai_cleared"]   for r in all_results]
    improvements = [r["wait_imp"]     for r in all_results]

    x = np.arange(len(scenario_names))
    width = 0.35

    fig, axs = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        "Generalization Test — Trained RL Agent vs Fixed-Timer on UNSEEN Traffic Scenarios",
        fontsize=15, fontweight="bold"
    )

    BASE_COLOR = "#e74c3c"
    AI_COLOR   = "#2ecc71"

    # --- Panel 1: Average Wait Time per Scenario ---
    ax = axs[0, 0]
    b1 = ax.bar(x - width/2, base_waits, width, label="Fixed 30-sec Timer", color=BASE_COLOR)
    b2 = ax.bar(x + width/2, ai_waits,   width, label="Adaptive RL Agent",  color=AI_COLOR)
    ax.set_title("Average Wait Time (sec) — lower is better", fontweight="bold")
    ax.set_ylabel("Seconds / Vehicle")
    ax.set_xticks(x); ax.set_xticklabels(scenario_names, fontsize=8, fontweight="bold")
    ax.legend(); ax.grid(True, axis="y", alpha=0.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.2f}s", xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # --- Panel 2: Average Queue Length (Cars) per Scenario ---
    ax = axs[0, 1]
    b3 = ax.bar(x - width/2, base_queues, width, label="Fixed 30-sec Timer", color=BASE_COLOR)
    b4 = ax.bar(x + width/2, ai_queues,   width, label="Adaptive RL Agent",  color=AI_COLOR)
    ax.set_title("Average Queue Length (Cars) — lower is better", fontweight="bold")
    ax.set_ylabel("Mean Vehicles Queued")
    ax.set_xticks(x); ax.set_xticklabels(scenario_names, fontsize=8, fontweight="bold")
    ax.legend(); ax.grid(True, axis="y", alpha=0.5)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # --- Panel 3: Total Throughput (Cars Cleared) per Scenario ---
    ax = axs[1, 0]
    b5 = ax.bar(x - width/2, base_cleared, width, label="Fixed 30-sec Timer", color=BASE_COLOR)
    b6 = ax.bar(x + width/2, ai_cleared,   width, label="Adaptive RL Agent",  color=AI_COLOR)
    ax.set_title("Total Throughput (Cars Cleared) — higher is better", fontweight="bold")
    ax.set_ylabel("Vehicles Cleared")
    ax.set_xticks(x); ax.set_xticklabels(scenario_names, fontsize=8, fontweight="bold")
    ax.legend(); ax.grid(True, axis="y", alpha=0.5)
    for bar in list(b5) + list(b6):
        h = bar.get_height()
        ax.annotate(f"{int(h)}", xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # --- Panel 4: Wait Time Improvement % across Scenarios ---
    ax = axs[1, 1]
    bar_colors = [AI_COLOR if v > 20 else "#f39c12" if v > 0 else BASE_COLOR for v in improvements]
    bars = ax.bar(scenario_names, improvements, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax.set_title("Wait Time Improvement over Baseline (%)", fontweight="bold")
    ax.set_ylabel("Improvement (%)")
    ax.set_xticks(range(len(scenario_names))); ax.set_xticklabels(scenario_names, fontsize=8, fontweight="bold")
    ax.axhline(0,  color="black",  linewidth=0.8, linestyle="--")
    ax.axhline(20, color="#f39c12", linewidth=1.0, linestyle=":", label="20% threshold")
    ax.legend(fontsize=9); ax.grid(True, axis="y", alpha=0.5)
    for bar, val in zip(bars, improvements):
        ax.annotate(f"{val:+.1f}%", xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved generalization report to {save_path}")

def plot_fixed_timer_sweep(intervals, base_waits, base_queues, base_cleared, ai_wait, ai_queue, ai_cleared, save_path="results/fixed_timer_sweep.png"):
    """
    Plots benchmark sweep comparing fixed-timer intervals (15s, 20s, 30s, 45s, 60s) against the Adaptive RL Agent.
    """
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Fixed-Timer Interval Sensitivity Sweep vs Adaptive RL Agent", fontsize=15, fontweight="bold")

    x_labels = [f"{i}s" for i in intervals]
    x = np.arange(len(intervals))

    # Panel 1: Wait Time
    axs[0].plot(x, base_waits, marker='o', color='#e74c3c', linewidth=2, label='Fixed Timer (varies)')
    axs[0].axhline(ai_wait, color='#2ecc71', linestyle='--', linewidth=2.5, label=f'Adaptive RL ({ai_wait:.2f}s)')
    axs[0].set_title("Average Wait Time (sec)", fontweight="bold")
    axs[0].set_xlabel("Fixed Timer Interval")
    axs[0].set_ylabel("Seconds / Vehicle")
    axs[0].set_xticks(x); axs[0].set_xticklabels(x_labels)
    axs[0].legend(); axs[0].grid(True, alpha=0.5)

    # Panel 2: Queue Length
    axs[1].plot(x, base_queues, marker='s', color='#e74c3c', linewidth=2, label='Fixed Timer (varies)')
    axs[1].axhline(ai_queue, color='#2ecc71', linestyle='--', linewidth=2.5, label=f'Adaptive RL ({ai_queue:.1f})')
    axs[1].set_title("Average Queue Length (Vehicles)", fontweight="bold")
    axs[1].set_xlabel("Fixed Timer Interval")
    axs[1].set_ylabel("Vehicles Queued")
    axs[1].set_xticks(x); axs[1].set_xticklabels(x_labels)
    axs[1].legend(); axs[1].grid(True, alpha=0.5)

    # Panel 3: Throughput
    axs[2].plot(x, base_cleared, marker='^', color='#e74c3c', linewidth=2, label='Fixed Timer (varies)')
    axs[2].axhline(ai_cleared, color='#2ecc71', linestyle='--', linewidth=2.5, label=f'Adaptive RL ({int(ai_cleared)})')
    axs[2].set_title("Total Throughput (Cars Cleared)", fontweight="bold")
    axs[2].set_xlabel("Fixed Timer Interval")
    axs[2].set_ylabel("Vehicles Cleared")
    axs[2].set_xticks(x); axs[2].set_xticklabels(x_labels)
    axs[2].legend(); axs[2].grid(True, alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved fixed-timer sensitivity sweep plot to {save_path}")
