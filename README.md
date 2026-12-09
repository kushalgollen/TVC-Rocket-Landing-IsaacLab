# 3D TVC Rocket Landing in Isaac Lab

Autonomous 6-DoF propulsive landing of a Thrust-Vector-Controlled (TVC) rocket trained with **PPO (RSL-RL)** in **Isaac Lab** using the kit-less **Newton** physics backend.

The agent learns to execute a **hoverslam (suicide burn)** from 40–55 m altitude under randomized initial tilt, lateral drift, 50 ms actuator latency, and stochastic wind gusts—reaching a **96.3% landing success rate** across 2,048 randomized episodes.

| Parallel Rollout (16 Envs) | Close-up TVC Hoverslam |
| :---: | :---: |
| ![Parallel Rollout](assets/demo_16envs.gif) | ![Close-up Hoverslam](assets/demo_closeup.gif) |

### Why this project?
Propulsive landing is a classic coupled, non-linear control problem: thrust acts below the center of mass, creating an inverted-pendulum dynamic that must be stabilized in 3D while simultaneously killing vertical and horizontal velocity before touchdown.

Using **Isaac Lab + Newton** makes it possible to simulate thousands of 6-DoF boosters in parallel on a single GPU, turning what is usually a fragile analytical trajectory optimization problem into an end-to-end RL policy that handles crosswinds, gusts, and actuator lag out of the box.

---

## README Structure
- [System Architecture & Physics](#system-architecture--physics)
  - [Booster Model & USD Pipeline](#booster-model--usd-pipeline)
  - [TVC Actuation & Wind Model](#tvc-actuation--wind-model)
  - [Environment Specification](#environment-specification)
- [Engineering Journey (v1 → v3)](#engineering-journey-v1--v3)
  - [v1 → v2: From Hard Slams to Hoverslam](#v1--v2-from-hard-slams-to-hoverslam)
  - [The PPO Entropy Challenge](#the-ppo-entropy-challenge)
  - [v3: Crosswinds & Ground Boundary Layer](#v3-crosswinds--ground-boundary-layer)
  - [Visualizing TVC Without Hurting Physics](#visualizing-tvc-without-hurting-physics)
- [Evaluation & Telemetry](#evaluation--telemetry)
- [Quick Start](#quick-start)
- [Credits](#credits)

---

## System Architecture & Physics

### Booster Model & USD Pipeline

Running mesh-to-mesh collisions on a detailed Falcon 9 asset introduces contact jitter and slows down parallel rollouts. To keep Newton fast (~90 FPS at 16 envs) while preserving visual fidelity, **physics and visuals are decoupled**:

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| **Mass** | `10.0 kg` | Rigid body with analytical center of mass at `(0, 0, 0)` |
| **Diagonal Inertia** | `[3.49, 3.49, 0.31] kg·m²` | Solid cylinder approximation ($H = 2.0\text{ m}, R = 0.25\text{ m}$) |
| **Collider** | Invisible cylinder (`2.0 m × 0.25 m`) | Clean, jitter-free ground contact |
| **Visual Mesh** | Falcon 9 booster (`.usda` layer) | Non-destructive wrapper referencing `.usdz` |

> **Design Note — Why `.usda` wrappers instead of re-exporting `.usdc`?**  
> Exporting modified stages from memory broke relative texture/mesh references inside the `.usdz` archive. Using lightweight ASCII `.usda` wrapper layers cleanly references the source asset, programmatically deactivates unused parts (Dragon 2 capsule, signage), normalizes scale/origin, and injects `RigidBodyAPI` / `MassAPI` without duplicating heavy binary assets.

### TVC Actuation & Wind Model

Real rocket engines cannot change thrust or gimbal angle instantaneously. Raw policy actions `[-1, 1]` are mapped to physical targets and passed through a **first-order low-pass filter** ($\tau = 50\text{ ms}$):

```python
# First-order actuator lag (tau = 50 ms)
self.alpha = self.step_dt / (self.cfg.actuator_tau + self.step_dt)
self.actuator_state += self.alpha * (targets - self.actuator_state)

# Thrust vector in body frame + torque from nozzle lever arm (L)
fx = T * torch.sin(gy)
fy = -T * torch.sin(gx) * torch.cos(gy)
fz = T * torch.cos(gx) * torch.cos(gy)

tx = L * fy
ty = -L * fx
tz = -0.2 * ang_vel_b[:, 2]  # Light roll damping
```

Lateral disturbances combine a per-episode steady crosswind ($\pm 15\text{ N}$ on X/Y) with per-step gusts ($\pm 3\text{ N}$), attenuated near the ground by a **3 m boundary layer**:

```python
alt = torch.clamp(root_pos_w[:, 2] - env_origins[:, 2] - 1.0, min=0.0)
wind_scale = torch.clamp(alt / 3.0, min=0.0, max=1.0).unsqueeze(-1)
wind_w = (self.wind_force + gust) * wind_scale
```

### Environment Specification

| Component | Details |
| :--- | :--- |
| **Observation Space (15D)** | Relative position `(3)`, linear velocity `(3)`, projected gravity `(3)`, angular velocity `(3)`, filtered actuator state `(3)` |
| **Action Space (3D)** | Normalized throttle `[-1, 1]`, gimbal X `[-1, 1]`, gimbal Y `[-1, 1]` |
| **Initial Randomization** | Altitude `40–55 m`, XY offset `±8 m`, roll/pitch `±15°`, lateral velocity `±3 m/s`, vertical velocity `0 to -5 m/s` |
| **Success Criterion** | Touchdown speed `< 1.5 m/s`, upright alignment `> 0.94`, held steadily on the pad for `1.0 s` (50 steps) with engine cutoff |

---

## Engineering Journey (v1 → v3)

Most of the work in this project wasn't setting up the simulator—it was diagnosing why the RL agent kept finding creative ways to fail, and fixing each failure mode systematically.

### v1 → v2: From Hard Slams to Hoverslam
* **The Problem:** The first baseline (`v1`) converged quickly toward the pad, but exploited single-frame touchdown detection by slamming into the ground at `2–3 m/s` or bouncing on contact. Adding the `50 ms` actuator lag made things worse: the policy reacted too late near the ground and entered gimbal oscillations.
* **The Fix:**
  1. Replaced single-frame touchdown with a **1-second hold criterion** (`50 steps` at `< 1.5 m/s` and `upright > 0.94`) paired with an engine-cutoff reward (`rew_stay`).
  2. Added a **piecewise 3D velocity guidance corridor** with heavier tracking weights below `10 m` and `5 m`, plus a quadratic speed wall below `4 m`.
  3. Set the **time penalty to zero below `5 m`**—removing rush pressure near the pad immediately eliminated hard impacts and produced a clean hoverslam.

```python
# Hold softly on the pad for 1.0 s (50 steps) and shut down the engine
on_ground = alt < 0.15
is_soft = on_ground & (impact_speed < 1.5) & (upright > 0.94)
self.landed_steps = torch.where(is_soft, self.landed_steps + 1, torch.zeros_like(self.landed_steps))

rew_stay = 1.0 * is_soft.float() - 0.5 * (T / max_thrust) * is_soft.float()
completed_landing = self.landed_steps >= 50
```

### The PPO Entropy Challenge
> **Key Takeaway:** In continuous 6-DoF rocket control, policy entropy is a knife-edge between local optima and touchdown jitter.

* **Too little entropy (early collapse):** The agent got trapped in conservative local optima—either hovering indefinitely to avoid crash penalties, or diving straight down to terminate the episode early.
* **Too much entropy (late training):** The policy could reach the pad, but high action variance injected noisy gimbal commands right before contact, tipping the booster over during the final meter.
* **The Fix:** Tuned PPO's exploration balance (`entropy_coef` and action std schedule) alongside dense, smooth shaping rewards (`rew_brake_track` and action-rate smoothing `rew_smooth`). This kept exploration alive early on to discover aggressive braking trajectories while letting action variance tighten naturally in the final landing corridor.

### v3: Crosswinds & Ground Boundary Layer
* **The Problem:** Applying full lateral wind ($\pm 15\text{ N}$) + gusts ($\pm 3\text{ N}$) all the way down to `z = 0` caused a subtle failure: the rocket landed cleanly, shut off its engine, and was then blown over *while sitting on the pad* during the 1-second hold window.
* **The Fix:** Introducing the **3 m ground boundary layer** (`wind_scale`) solved post-touchdown tip-overs while preserving full disturbance rejection in flight. The resulting policy (`tvc_wind_v3.pt`) leans into the crosswind during descent and straightens up right before touchdown.

### Visualizing TVC Without Hurting Physics
To make thrust modulation and gimbal corrections immediately visible without adding rigid-body or particle overhead, the engine plume is rendered with GPU-batched `VisualizationMarkers`—combining an **orange outer cone** and a **shorter yellow-white incandescent inner core** with $\pm 8\%$ high-frequency flicker, driven directly by `actuator_state`.

---

## Evaluation & Telemetry

Evaluated across **2,048 randomized episodes** with crosswinds and gusts active (`checkpoints/tvc_wind_v3.pt`):

* **Success Rate:** `96.3%`
* **Touchdown Precision:** The vast majority of landings cluster tightly within a `0.5 m` radius of pad center.

<p align="center">
  <img src="assets/landing_dispersion.png" width="48%" alt="Landing Dispersion"/>
</p>

The single-episode telemetry below highlights the learned **hoverslam profile**: aggressive deceleration near the ground, active TVC gimbal stabilization against initial tilt and wind, and clean engine cutoff at touchdown.

<p align="center">
  <img src="assets/telemetry_profile.png" width="95%" alt="Telemetry Profile"/>
</p>

---

## Quick Start

### 0. Clone & Pull Checkpoints (Git LFS)
> **Note:** Model checkpoints (`.pt`) are currently tracked via Git LFS. Make sure Git LFS is installed before running `play` or evaluation, otherwise the checkpoint files will only be 131-byte pointers.

```bash
git clone [https://github.com/kushalgollen/TVC-Rocket-Landing-IsaacLab.git](https://github.com/kushalgollen/TVC-Rocket-Landing-IsaacLab.git)
cd TVC-Rocket-Landing-IsaacLab
git lfs install && git lfs pull
uv sync
```

### 1. Play Trained Policy (16 Parallel Envs)
```bash
uv run isaaclab play \
  --rl_library rsl_rl \
  --task TvcRocketLanding-Landing-Tvc-Rocket-Direct \
  --num_envs 16 \
  --visualizer newton \
  --checkpoint checkpoints/tvc_wind_v3.pt
```

### 2. Play Single-Env Close-up
```bash
uv run isaaclab play \
  --rl_library rsl_rl \
  --task TvcRocketLanding-Landing-Tvc-Rocket-Direct \
  --num_envs 1 \
  --visualizer newton \
  --checkpoint checkpoints/tvc_wind_v3.pt
```

### 3. Run Evaluation & Telemetry Plots
To reproduce the **2,048-episode dispersion** and **single-episode telemetry** plots directly without running training:
```bash
uv run python scripts/eval_telemetry.py \
  --checkpoint checkpoints/tvc_wind_v3.pt
```

### 4. Train from Scratch
```bash
uv run isaaclab train \
  --rl_library rsl_rl \
  --task TvcRocketLanding-Landing-Tvc-Rocket-Direct \
  --num_envs 4096 \
  --max_iterations 2000
```

---

## Credits

* **3D Assets:** Falcon 9 booster & landing pad model by **Forest Katsch** (CC-BY), adapted into USD layers for Isaac Lab.
* **Frameworks:** Built with [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab), Newton physics backend, and [RSL-RL](https://github.com/leggedrobotics/rsl_rl).