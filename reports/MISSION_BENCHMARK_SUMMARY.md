# Autonomous UGV 100m Corridor Benchmark Report

**Execution Date:** 2026-12-01 18:40:33

## 1. Executive Performance Metrics

| Metric | Value | Units |
| :--- | :--- | :--- |
| **Mission Status** | `SUCCESS` | - |
| **Total Mission Time** | **209.58** | s |
| **Total Distance Traveled** | **112.90** | m |
| **Average Linear Speed** | 0.54 | m/s |
| **Maximum Linear Speed** | 0.61 | m/s |
| **Average Angular Speed** | 0.074 | rad/s |
| **Min Dynamic Obstacle Clearance** | **1.30** | m |
| **Dynamic Obstacles Evaluated** | 5 (W1, W2, W3, W4, W5) | units |
| **Total Collision Count** | **0** | incidents |

## 2. Waypoint Split Times

| Waypoint ID | Split Time (s) | Cumulative Dist (m) | Coordinate (x, y) |
| :--- | :--- | :--- | :--- |
| **W1** | 34.20 | 19.17 | `(19.17, 0.02)` |
| **W2** | 82.98 | 44.00 | `(39.28, 5.61)` |
| **W3** | 123.08 | 66.46 | `(59.26, -3.63)` |
| **W4** | 163.08 | 89.13 | `(79.42, 2.46)` |
| **W5** | 209.58 | 112.90 | `(99.36, 0.20)` |

## 3. Dynamic Obstacle Trajectory & Corridor Layout

- **W1 Corridor (x ≈ 16m):** `dynamic_obs_w1` - Oncoming Head-on (yaw = 180°)
- **W2 Corridor (x ≈ 32m):** `dynamic_obs_w2` - Left Lateral Cross (yaw = -90°)
- **W3 Corridor (x ≈ 55m):** `dynamic_obs_w3` - Right Lateral Cross (yaw = +90°)
- **W4 Corridor (x ≈ 73m):** `dynamic_obs_w4` - Diagonal Oncoming Intercept (yaw = -135°)
- **W5 Gateway (x ≈ 94m):** `dynamic_obs_w5` - Sentinel Blocker (yaw = 180°)

## 4. Behavioral Decision Distribution

```json
{
  "PROCEED": 1011,
  "AVOID": 1008,
  "WAIT": 0,
  "STOP": 6,
  "EMERGENCY_STOP": 0,
  "RECOVERY_REVERSE": 64
}
```
