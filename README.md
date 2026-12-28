# Predictive World Model for Autonomous Driving

A research prototype that asks: can a driving agent act more safely if it first predicts how the vehicles around it will move, scores its possible paths against those predictions, and falls back to a safe stop when the risk is too high?

> **The source code is private.** This page shows what the system does and where it stands.
> Code walkthroughs and architecture are available on request:
> [email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20predictive-world-model-driving) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## What it does

- **Data collection in CARLA:** records the ego vehicle, nearby actors and front-camera images in synchronous simulation.
- **Trajectory dataset:** actor tracks become heading-aligned windows, split by episode to avoid leakage between training and test.
- **Forecasting:** a constant-velocity baseline plus LSTM and Transformer models in PyTorch predict where each actor will be in the next seconds.
- **Path planning:** candidate paths from a bicycle model are scored against the predicted futures of all nearby actors.
- **Safety fallback:** a rule-based gate accepts a path or requests a stop when clearance or time-to-collision limits are broken.
- **Experiment harness:** three closed-loop modes (autopilot, constant-velocity prediction, learned prediction) with identical seeds, so they can be compared fairly.

Ego-motion can come from my [visual odometry module](https://github.com/rahulgupta-techlab/visual-slam-3d-reconstruction).

## Results

**No empirical results yet.** The components and the CARLA harness are implemented and unit-tested, but the closed-loop simulator runs have not been carried out. No performance is claimed until they are.

Planned evaluation:

| dimension | metrics |
| --- | --- |
| Forecasting | ADE, FDE, miss rate |
| Safety | collision rate, near-collision rate, minimum time-to-collision |
| Driving | route completion, travel time |
| Comfort | acceleration and jerk |
| Introspection | risk recall, false-alarm rate, uncertainty calibration |
| Runtime | inference and planning latency |

Safety comparisons will account for distance travelled and speed, so a system that simply stops does not look safer than it is.

## Tech stack

Python · PyTorch · CARLA 0.9.15 · NumPy · pandas · pytest · GitHub Actions

## Status

Research prototype for simulation only, not safety-certified. Next step: repeated-seed CARLA runs and an honest comparison of the three modes.

## Access to the code

The full source code is in a private repository. Access is given on request, read-only:
[email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20predictive-world-model-driving) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## License

Copyright (c) 2026 Rahul Gupta. All rights reserved. See [LICENSE](LICENSE).
