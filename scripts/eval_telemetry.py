import argparse
import inspect
import os

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import parse_env_cfg
from rsl_rl.models import MLPModel
from rsl_rl.runners import OnPolicyRunner

import tvc_rocket_landing  # registra il task
from tvc_rocket_landing.tasks.landing_direct.config.tvc_rocket.agents.rsl_rl_ppo_cfg import PPORunnerCfg

# 1. Argomenti da riga di comando
parser = argparse.ArgumentParser(description="Valutazione senza bias e telemetria TVC Rocket Landing")
parser.add_argument("--task", type=str, default="TvcRocketLanding-Landing-Tvc-Rocket-Direct")
parser.add_argument("--checkpoint", type=str, default="checkpoints/tvc_wind_v3.pt")
parser.add_argument("--num_envs", type=int, default=512)
add_launcher_args(parser)
args_cli = parser.parse_args()


def main():
    os.makedirs("assets", exist_ok=True)

    # 2. Carica env_cfg prima di launch_simulation così rileva Newton senza Kit
    env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=args_cli.num_envs)

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env)
        raw_env = env.unwrapped

        # 3. Converte la cfg di Isaac Lab nel formato atteso da rsl_rl (MLPModel + distribution_cfg)
        agent_cfg = PPORunnerCfg().to_dict()
        valid_mlp_keys = set(inspect.signature(MLPModel.__init__).parameters.keys()) | {"class_name"}

        for role in ("actor", "critic"):
            if role in agent_cfg and isinstance(agent_cfg[role], dict):
                sub = agent_cfg[role]
                if sub.get("stochastic", False) and not sub.get("distribution_cfg"):
                    sub["distribution_cfg"] = {
                        "class_name": "GaussianDistribution",
                        "init_std": sub.get("init_noise_std", 1.0),
                        "std_type": sub.get("noise_std_type", "scalar"),
                    }
                agent_cfg[role] = {k: v for k, v in sub.items() if k in valid_mlp_keys}

        # 4. Carica la policy allenata
        runner = OnPolicyRunner(env, agent_cfg, log_dir=None, device="cuda:0")
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device="cuda:0")

        # 5. Valutazione senza bias: esattamente 1 episodio per ciascuno dei num_envs ambienti
        num_envs = raw_env.num_envs
        finished = torch.zeros(num_envs, dtype=torch.bool, device="cuda:0")
        counts = {"success": 0, "hard_crash": 0, "air_flip": 0, "timeout": 0}
        landing_xy = []
        landing_tilt_deg = []

        # Buffer telemetria per l'ambiente 0
        traj_captured = False
        buf = {k: [] for k in ["t", "alt", "vz", "thrust", "gx", "gy", "tilt"]}
        step_dt = raw_env.step_dt

        obs = env.get_observations()
        if isinstance(obs, tuple):
            obs = obs[0]

        print(f"[INFO] Valutazione senza bias su {num_envs} episodi (1 per ambiente)...")

        while not finished.all():
            with torch.inference_mode():
                actions = policy(obs)

            # Leggi stato prima dello step (così catturiamo lo stato esatto prima del reset automatico)
            rel_pos = raw_env.rocket.data.root_pos_w.torch - raw_env.scene.env_origins
            lin_vel = raw_env.rocket.data.root_lin_vel_w.torch
            upright = -raw_env.rocket.data.projected_gravity_b.torch[:, 2]
            tilt_deg = torch.rad2deg(torch.acos(torch.clamp(upright, -1.0, 1.0)))
            act = raw_env.actuator_state  # [T, gx, gy]
            landed_before = raw_env.landed_steps.clone()

            if not traj_captured and not finished[0]:
                buf["t"].append(len(buf["t"]) * step_dt)
                buf["alt"].append(float(torch.clamp(rel_pos[0, 2] - 1.0, min=0.0)))
                buf["vz"].append(float(lin_vel[0, 2]))
                buf["thrust"].append(float(act[0, 0]))
                buf["gx"].append(float(torch.rad2deg(act[0, 1])))
                buf["gy"].append(float(torch.rad2deg(act[0, 2])))
                buf["tilt"].append(float(tilt_deg[0]))

            obs, _, dones, _ = env.step(actions)

            # Considera solo gli ambienti che finiscono per la PRIMA volta
            new_done = dones.bool() & (~finished)
            done_ids = torch.nonzero(new_done, as_tuple=False).squeeze(-1)

            if len(done_ids) > 0:
                finished[done_ids] = True
                alt_d = torch.clamp(rel_pos[done_ids, 2] - 1.0, min=0.0)
                upright_d = upright[done_ids]
                landed_d = landed_before[done_ids]

                is_succ = landed_d >= 49
                is_air_flip = (~is_succ) & (upright_d < 0.35)
                is_hard = (~is_succ) & (~is_air_flip) & (alt_d < 0.25)
                is_timeout = (~is_succ) & (~is_air_flip) & (~is_hard)

                counts["success"] += int(is_succ.sum().item())
                counts["air_flip"] += int(is_air_flip.sum().item())
                counts["hard_crash"] += int(is_hard.sum().item())
                counts["timeout"] += int(is_timeout.sum().item())

                succ_ids = done_ids[is_succ]
                if len(succ_ids) > 0:
                    landing_xy.append(rel_pos[succ_ids, :2].cpu().numpy())
                    landing_tilt_deg.append(tilt_deg[succ_ids].cpu().numpy())

                if 0 in done_ids.tolist():
                    traj_captured = True

        # --- RISULTATI NUMERICI ---
        total_episodes = num_envs
        success_count = counts["success"]
        success_rate = 100.0 * success_count / total_episodes
        xy_all = np.concatenate(landing_xy, axis=0) if landing_xy else np.zeros((1, 2))
        radial_err = np.linalg.norm(xy_all, axis=1)
        tilt_all = np.concatenate(landing_tilt_deg, axis=0) if landing_tilt_deg else np.zeros(1)

        print("\n" + "=" * 50)
        print(f"Episodi valutati : {total_episodes}")
        print(f"Success Rate     : {success_rate:.2f}% ({success_count}/{total_episodes})")
        print(f"  - Hard crash   : {counts['hard_crash']}")
        print(f"  - Air flip     : {counts['air_flip']}")
        print(f"  - Timeout      : {counts['timeout']}")
        print(f"Errore XY medio  : {np.mean(radial_err):.3f} m (mediana CEP50: {np.median(radial_err):.3f} m)")
        print(f"Inclinazione avg : {np.mean(tilt_all):.2f} deg")
        print("=" * 50 + "\n")

        # --- GRAFICO 1: TELEMETRIA HOVERSLAM ---
        plt.style.use("dark_background")
        fig, axs = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
        fig.suptitle("TVC Rocket Landing — Telemetry Profile (Hoverslam)", fontsize=14, fontweight="bold")

        t = buf["t"]
        axs[0, 0].plot(t, buf["alt"], color="#00d4ff", lw=2)
        axs[0, 0].set_ylabel("Altitude [m]")
        axs[0, 0].set_title("Altitude")
        axs[0, 0].grid(alpha=0.25)

        axs[0, 1].plot(t, buf["vz"], color="#ff9f1c", lw=2)
        axs[0, 1].axhline(0, color="white", ls="--", alpha=0.4)
        axs[0, 1].set_ylabel("Vertical Vel [m/s]")
        axs[0, 1].set_title("Vertical Velocity (Vz)")
        axs[0, 1].grid(alpha=0.25)

        axs[1, 0].plot(t, buf["thrust"], color="#ff4d6d", lw=2)
        axs[1, 0].set_xlabel("Time [s]")
        axs[1, 0].set_ylabel("Thrust [N]")
        axs[1, 0].set_title("Engine Thrust")
        axs[1, 0].grid(alpha=0.25)

        axs[1, 1].plot(t, buf["gx"], label="Gimbal X", color="#72efdd", lw=1.8)
        axs[1, 1].plot(t, buf["gy"], label="Gimbal Y", color="#c77dff", lw=1.8)
        axs[1, 1].plot(t, buf["tilt"], label="Rocket Tilt", color="#ffd166", lw=1.5, ls="--")
        axs[1, 1].set_xlabel("Time [s]")
        axs[1, 1].set_ylabel("Angle [deg]")
        axs[1, 1].set_title("TVC Gimbal & Rocket Tilt")
        axs[1, 1].legend(loc="upper right", fontsize=8)
        axs[1, 1].grid(alpha=0.25)

        plt.tight_layout()
        plt.savefig("assets/telemetry_profile.png", dpi=200)
        plt.close()

        # --- GRAFICO 2: DISPERSIONE ATTERRAGGIO (BULLSEYE) ---
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(xy_all[:, 0], xy_all[:, 1], s=12, alpha=0.6, color="#00d4ff", label="Touchdowns")
        for r, col in [(0.5, "#06d6a0"), (1.0, "#ffd166"), (2.0, "#ef476f")]:
            circle = plt.Circle((0, 0), r, color=col, fill=False, ls="--", lw=1.5, label=f"r = {r} m")
            ax.add_patch(circle)
        ax.set_xlim(-3.0, 3.0)
        ax.set_ylim(-3.0, 3.0)
        ax.set_aspect("equal")
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_title(f"Landing Dispersion (Success Rate: {success_rate:.1f}%)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.25)

        plt.tight_layout()
        plt.savefig("assets/landing_dispersion.png", dpi=200)
        plt.close()

        print("[INFO] Grafici salvati in assets/telemetry_profile.png e assets/landing_dispersion.png")
        env.close()


if __name__ == "__main__":
    main()