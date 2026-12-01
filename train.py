import os
import argparse
import torch

import config
import sumo_rl

from agent import DQNAgent
from metrics import MetricsTracker

def train(render_vis=False):
    print("      Adaptive Traffic Signal RL Agent — Training Stage")

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    env = sumo_rl.SumoEnvironment(
        net_file='sumo_config/single-intersection.net.xml',
        route_file='sumo_config/single-intersection.rou.xml',
        use_gui=render_vis,
        num_seconds=config.MAX_STEPS,
        single_agent=True
    )
    
    agent = DQNAgent(state_dim=config.STATE_DIM, action_dim=config.ACTION_DIM)
    tracker = MetricsTracker()

    for episode in range(1, config.NUM_EPISODES + 1):
        state, _ = env.reset()
        done = False
        episode_reward = 0.0

        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.memory.push(state, action, reward, next_state, done)
            agent.learn()

            state = next_state
            episode_reward += reward

        if episode % config.TARGET_UPDATE_FREQ == 0:
            agent.update_target_network()

        agent.update_epsilon()

        tracker.add_episode(
            reward=episode_reward,
            avg_queue=info.get('system_total_stopped', 0),
            cleared=0,
            avg_wait=float(info.get('system_mean_waiting_time', 0.0))
        )

        avg_reward_100 = float(torch.tensor(tracker.rewards[-100:]).mean().item())
        avg_wait_100 = float(torch.tensor(tracker.avg_wait_times[-100:]).mean().item())

        if episode % config.SAVE_FREQ == 0:
            checkpoint_data = {
                "episode": episode,
                "model": agent.policy_net.state_dict(),
                "target": agent.target_net.state_dict(),
                "optimizer": agent.optimizer.state_dict(),
                "epsilon": agent.epsilon,
                "reward": episode_reward,
                "avg_reward_100": avg_reward_100
            }
            torch.save(checkpoint_data, config.CHECKPOINT_PATH)
            torch.save(checkpoint_data, f"checkpoints/checkpoint_ep{episode}.pth")

        print(
            f"Episode {episode:3d}/{config.NUM_EPISODES} | "
            f"Reward: {episode_reward:7.1f} | "
            f"100-Ep Avg Reward: {avg_reward_100:7.1f} | "
            f"100-Ep Avg Wait: {avg_wait_100:5.1f}s | "
            f"Epsilon: {agent.epsilon:.3f}"
        )

    tracker.plot_training(save_path="results/training_results.png")
    print("\nTraining Finished Successfully!")
    print(f"  Model Checkpoint → {config.CHECKPOINT_PATH}")
    print("  Training Plot    → results/training_results.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Traffic Signal RL Agent")
    parser.add_argument("--render", action="store_true", help="Enable SUMO GUI rendering")
    args = parser.parse_args()

    train(render_vis=args.render)
