"""
evaluate.py — Unified Evaluation Script (With Paired SUMO Seeds & Phase Switch Diagnostic)
=========================================================================================
Runs three core evaluation phases using fixed, paired SUMO random seeds:
  Phase 1 → Standard Benchmark  : RL agent vs Fixed-Timer on TRAINING traffic scenario
  Phase 2 → Generalization Test : RL agent vs Fixed-Timer on 3 UNSEEN scenarios
  Phase 3 → Multi-Interval Sweep: Sensitivity test against 15s, 20s, 30s, 45s, 60s fixed timers

Generates output PNGs in results/:
  • benchmark_comparison.png    — Phase 1 bar chart
  • generalization_report.png   — Phase 2 four-panel chart
  • fixed_timer_sweep.png       — Multi-interval sensitivity plot
"""

import argparse
import os
import numpy as np
import torch

import config
import sumo_rl

from agent import DQNAgent
from metrics import plot_benchmark_comparison, plot_generalization_results, plot_fixed_timer_sweep

# ── Traffic scenario definitions ─────────────────────────────────────────────
NET_FILE = "sumo_config/single-intersection.net.xml"

TRAINING_ROUTE = "sumo_config/single-intersection.rou.xml"   # N-S=20%, W-E=50%

UNSEEN_SCENARIOS = [
    {
        "name": "Reversed Load (N-S 50%, W-E 20%)",
        "route_file": "sumo_config/unseen_scenario1_reversed.rou.xml",
    },
    {
        "name": "Rush Hour (Both 80%)",
        "route_file": "sumo_config/unseen_scenario2_rush_hour.rou.xml",
    },
    {
        "name": "Balanced Load (Both 40%)",
        "route_file": "sumo_config/unseen_scenario3_balanced.rou.xml",
    },
]

EVAL_SEEDS = [42, 100, 2024]
YELLOW_TIME = 2.0  # SUMO yellow time per phase switch

# ── Helper: run one scenario across fixed paired seeds ────────────────────────
def run_scenario(route_file, agent, use_timer=False, interval_sec=None, seeds=None, render=False):
    """
    Runs a SUMO scenario across a list of fixed seeds.
    use_timer=True  → Fixed cycling timer baseline (holds each green phase for interval_sec)
    use_timer=False → Trained RL agent
    sumo_seed=seed  → Pins SUMO's vehicle insertion/route RNG seed so comparison is strictly paired
    Returns: (rewards, waits, queues, cleared, switches)
    """
    if seeds is None:
        seeds = EVAL_SEEDS

    timer_interval = interval_sec if interval_sec is not None else config.FIXED_TIMER_INTERVAL

    rewards, waits, queues, cleared, switches = [], [], [], [], []

    for seed in seeds:
        env = sumo_rl.SumoEnvironment(
            net_file=NET_FILE,
            route_file=route_file,
            use_gui=render,
            num_seconds=config.MAX_STEPS,
            single_agent=True,
            sumo_seed=seed
        )

        steps_per_phase = max(1, timer_interval // env.delta_time)
        state, _ = env.reset()
        ts = env.traffic_signals[env.ts_ids[0]]
        num_phases = ts.num_green_phases

        done = False
        ep_reward, step = 0.0, 0
        ep_waits, ep_queues = [], []
        ep_cleared = 0
        ep_switches = 0
        prev_phase = ts.green_phase

        while not done:
            step += 1
            if use_timer:
                action = ((step - 1) // steps_per_phase) % num_phases
            else:
                action = agent.select_action(state)

            state, reward, terminated, truncated, info = env.step(action)
            curr_phase = ts.green_phase
            if curr_phase != prev_phase:
                ep_switches += 1
                prev_phase = curr_phase

            ep_waits.append(info.get("system_mean_waiting_time", 0.0))
            ep_queues.append(ts.get_total_queued())
            ep_cleared += env.sumo.simulation.getArrivedNumber()

            done = terminated or truncated
            ep_reward += reward

        rewards.append(ep_reward)
        waits.append(np.mean(ep_waits))
        queues.append(np.mean(ep_queues))
        cleared.append(ep_cleared)
        switches.append(ep_switches)

        env.close()

    return rewards, waits, queues, cleared, switches


# ── Phase 1: Standard benchmark on training scenario ─────────────────────────
def phase1_benchmark(agent, seeds, render):
    print("\n" + "=" * 70)
    print("  PHASE 1 — Standard Benchmark (Training Traffic Pattern)")
    print(f"  Seeds: {seeds} (Paired comparison)")
    print("=" * 70)

    print("\n  → Running Fixed 30-sec Timer Baseline...")
    b_r, b_w, b_q, b_c, b_sw = run_scenario(TRAINING_ROUTE, agent, use_timer=True,  seeds=seeds, render=render)

    print("  → Running Trained AI Agent...")
    a_r, a_w, a_q, a_c, a_sw = run_scenario(TRAINING_ROUTE, agent, use_timer=False, seeds=seeds, render=render)

    baseline_res = {
        "reward": np.mean(b_r),
        "avg_queue": np.mean(b_q),
        "cars_cleared": int(np.mean(b_c)),
        "avg_wait": np.mean(b_w),
        "switches": np.mean(b_sw),
        "yellow_time": np.mean(b_sw) * YELLOW_TIME
    }
    ai_res = {
        "reward": np.mean(a_r),
        "avg_queue": np.mean(a_q),
        "cars_cleared": int(np.mean(a_c)),
        "avg_wait": np.mean(a_w),
        "switches": np.mean(a_sw),
        "yellow_time": np.mean(a_sw) * YELLOW_TIME
    }

    wait_imp    = ((baseline_res["avg_wait"]    - ai_res["avg_wait"])    / max(1e-5, baseline_res["avg_wait"]))    * 100
    queue_imp   = ((baseline_res["avg_queue"]   - ai_res["avg_queue"])   / max(1e-5, baseline_res["avg_queue"]))   * 100
    cleared_imp = ((ai_res["cars_cleared"] - baseline_res["cars_cleared"]) / max(1e-5, baseline_res["cars_cleared"])) * 100

    print("\n" + "=" * 85)
    print("                   PHASE 1 — BENCHMARK RESULTS")
    print("=" * 85)
    print(f"{'Metric':<30} | {'Fixed 30-sec Timer':<18} | {'Adaptive RL Agent':<18} | {'Improvement'}")
    print("-" * 85)
    print(f"{'Avg Wait Time (sec)':<30} | {baseline_res['avg_wait']:<18.2f} | {ai_res['avg_wait']:<18.2f} | {wait_imp:+.1f}%")
    print(f"{'Avg Queue Length (cars)':<30} | {baseline_res['avg_queue']:<18.2f} | {ai_res['avg_queue']:<18.2f} | {queue_imp:+.1f}%")
    print(f"{'Total Cars Cleared':<30} | {baseline_res['cars_cleared']:<18d} | {ai_res['cars_cleared']:<18d} | {cleared_imp:+.1f}%")
    print(f"{'Phase Switches (count)':<30} | {baseline_res['switches']:<18.1f} | {ai_res['switches']:<18.1f} | {ai_res['switches']/max(1, baseline_res['switches']):.1f}x higher")
    print(f"{'Yellow Time Overhead (sec)':<30} | {baseline_res['yellow_time']:<18.1f}s| {ai_res['yellow_time']:<18.1f}s| {ai_res['yellow_time'] - baseline_res['yellow_time']:+.1f}s")
    print(f"{'Mean Episode Reward':<30} | {baseline_res['reward']:<18.1f} | {ai_res['reward']:<18.1f} |")
    print("=" * 85)

    plot_benchmark_comparison(ai_res, baseline_res, save_path="results/benchmark_comparison.png")


# ── Phase 2: Generalization test on unseen scenarios ─────────────────────────
def phase2_generalization(agent, seeds, render):
    print("\n" + "=" * 70)
    print("  PHASE 2 — Generalization Test (UNSEEN Traffic Scenarios)")
    print(f"  Seeds: {seeds} (Paired comparison across all 3 scenarios)")
    print("=" * 70)

    all_results = []

    for scenario in UNSEEN_SCENARIOS:
        print(f"\n  ▶ Scenario: {scenario['name']}")

        print("     → Fixed 30-sec Timer Baseline...")
        b_r, b_w, b_q, b_c, b_sw = run_scenario(scenario["route_file"], agent, use_timer=True,  seeds=seeds, render=render)

        print("     → Trained AI Agent...")
        a_r, a_w, a_q, a_c, a_sw = run_scenario(scenario["route_file"], agent, use_timer=False, seeds=seeds, render=render)

        wait_imp    = ((np.mean(b_w) - np.mean(a_w)) / max(1e-5, np.mean(b_w))) * 100
        queue_imp   = ((np.mean(b_q) - np.mean(a_q)) / max(1e-5, np.mean(b_q))) * 100
        cleared_imp = ((np.mean(a_c) - np.mean(b_c)) / max(1e-5, np.mean(b_c))) * 100

        result = {
            "scenario":     scenario["name"],
            "base_wait":    np.mean(b_w),
            "ai_wait":      np.mean(a_w),
            "wait_imp":     wait_imp,
            "base_queue":   np.mean(b_q),
            "ai_queue":     np.mean(a_q),
            "queue_imp":    queue_imp,
            "base_cleared": int(np.mean(b_c)),
            "ai_cleared":   int(np.mean(a_c)),
            "cleared_imp":  cleared_imp,
            "base_switches": np.mean(b_sw),
            "ai_switches":  np.mean(a_sw),
            "base_yellow":   np.mean(b_sw) * YELLOW_TIME,
            "ai_yellow":     np.mean(a_sw) * YELLOW_TIME,
            "base_reward":  np.mean(b_r),
            "ai_reward":    np.mean(a_r),
        }
        all_results.append(result)

        status = "✅ PASS" if wait_imp > 10 else "⚠️  MARGINAL" if wait_imp > 0 else "❌ FAIL"
        print(f"     Wait: {np.mean(b_w):.2f}s → {np.mean(a_w):.2f}s ({wait_imp:+.1f}%) | Queue: {np.mean(b_q):.1f} → {np.mean(a_q):.1f} | Switches: {np.mean(b_sw):.0f} → {np.mean(a_sw):.0f} (Yellow: {np.mean(a_sw)*YELLOW_TIME:.1f}s)  {status}")

    # Summary table
    print("\n" + "=" * 105)
    print("                              PHASE 2 — GENERALIZATION RESULTS SUMMARY")
    print("=" * 105)
    print(f"{'Scenario':<32} | {'Wait Base':<9} | {'Wait AI':<9} | {'Queue Base':<10} | {'Queue AI':<9} | {'RL Switches':<11} | {'Yellow Overhead'}")
    print("-" * 105)
    for r in all_results:
        status = "✅" if r["wait_imp"] > 10 else "⚠️" if r["wait_imp"] > 0 else "❌"
        print(f"{r['scenario']:<32} | {r['base_wait']:<9.2f} | {r['ai_wait']:<9.2f} | {r['base_queue']:<10.1f} | {r['ai_queue']:<9.1f} | {r['ai_switches']:<11.1f} | {r['ai_yellow']:<5.1f}s ({r['ai_yellow']/600*100:<4.1f}%)  {status}")

    avg_imp = np.mean([r["wait_imp"] for r in all_results])
    print("=" * 105)
    print(f"\n  Overall Average Wait Improvement: {avg_imp:+.1f}%")
    if avg_imp > 20:
        print("  VERDICT: ✅ Agent has learned a GENERALIZABLE strategy!")
    elif avg_imp > 0:
        print("  VERDICT: ⚠️  Agent works but may have partially overfit.")
    else:
        print("  VERDICT: ❌ Agent has OVERFIT to the training scenario.")

    plot_generalization_results(all_results, save_path="results/generalization_report.png")


# ── Phase 3: Multi-Interval Sensitivity Sweep ────────────────────────────────
def phase3_timer_sweep(agent, seeds, render=False):
    print("\n" + "=" * 70)
    print("  PHASE 3 — Multi-Interval Fixed-Timer Sensitivity Sweep")
    print("  Evaluating RL against 15s, 20s, 30s, 45s, and 60s Fixed Timers (Paired Seeds)")
    print("=" * 70)

    intervals = [15, 20, 30, 45, 60]
    base_waits, base_queues, base_cleared = [], [], []

    for interval in intervals:
        print(f"  → Running Fixed {interval}-sec Timer...")
        _, b_w, b_q, b_c, _ = run_scenario(TRAINING_ROUTE, agent, use_timer=True, interval_sec=interval, seeds=seeds, render=render)
        base_waits.append(np.mean(b_w))
        base_queues.append(np.mean(b_q))
        base_cleared.append(np.mean(b_c))

    print("  → Running Trained Adaptive RL Agent...")
    _, a_w, a_q, a_c, a_sw = run_scenario(TRAINING_ROUTE, agent, use_timer=False, seeds=seeds, render=render)
    ai_wait = np.mean(a_w)
    ai_queue = np.mean(a_q)
    ai_cleared = np.mean(a_c)

    print("\n" + "=" * 75)
    print("             FIXED-TIMER INTERVAL SENSITIVITY SWEEP SUMMARY")
    print("=" * 75)
    print(f"{'Baseline Controller':<25} | {'Avg Wait (sec)':<15} | {'Avg Queue (cars)':<18} | {'Throughput'}")
    print("-" * 75)
    for i, interval in enumerate(intervals):
        print(f"Fixed {interval}-sec Timer{' ' * (18 - len(str(interval)))} | {base_waits[i]:<15.2f} | {base_queues[i]:<18.2f} | {int(base_cleared[i]):d} cars")
    print("-" * 75)
    print(f"{'Adaptive RL Agent':<25} | {ai_wait:<15.2f} | {ai_queue:<18.2f} | {int(ai_cleared):d} cars")
    print("=" * 75)

    plot_fixed_timer_sweep(
        intervals, base_waits, base_queues, base_cleared,
        ai_wait, ai_queue, ai_cleared,
        save_path="results/fixed_timer_sweep.png"
    )


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Unified RL Evaluation: Benchmark + Generalization Test")
    parser.add_argument("--checkpoint", type=str, default=config.CHECKPOINT_PATH)
    parser.add_argument("--seeds",      nargs="+", type=int, default=EVAL_SEEDS, help="Fixed SUMO seeds for paired comparison")
    parser.add_argument("--render",     action="store_true", help="Enable SUMO GUI")
    parser.add_argument("--phase",      type=int, default=0,
                        help="0=all phases, 1=benchmark only, 2=generalization only, 3=timer sweep only")
    args = parser.parse_args()

    print("=" * 70)
    print("   ADAPTIVE TRAFFIC SIGNAL CONTROL — UNIFIED EVALUATION")
    print("=" * 70)

    os.makedirs("results", exist_ok=True)

    # Load agent
    agent = DQNAgent(state_dim=config.STATE_DIM, action_dim=config.ACTION_DIM)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        agent.policy_net.load_state_dict(checkpoint["model"])
        agent.policy_net.eval()
        agent.epsilon = 0.0
        print(f"\n  Checkpoint loaded: Episode {checkpoint.get('episode', 'N/A')}")
    except FileNotFoundError:
        print(f"\n  ERROR: Checkpoint not found at '{args.checkpoint}'")
        return

    if args.phase in (0, 1):
        phase1_benchmark(agent, args.seeds, args.render)

    if args.phase in (0, 2):
        phase2_generalization(agent, args.seeds, args.render)

    if args.phase in (0, 3):
        phase3_timer_sweep(agent, args.seeds, args.render)

    print("\n\n  All results saved to results/")
    print("  Done!")


if __name__ == "__main__":
    main()
