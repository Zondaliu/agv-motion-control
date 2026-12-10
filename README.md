# AGV Motion Control

I worked on trajectory generation, pose filtering, controller tuning and VDA 5050 integration for a differential-drive AGV in KIT's Industrial Mobile Robotics Lab. This standalone simulation demonstrates how to turn a route into a smooth reference, follow it with noisy pose measurements, and check whether gains selected on two routes carry over to a third.

![Reference route, tracking error, speed and pose filter lag](results/tracking_summary.png)

## What carries over from the lab

| Contribution | Implementation |
|---|---|
| Cubic Bézier trajectory | Construct control points from neighboring waypoints and scale tension with the change in direction. Sample each curve at 20 intervals and mark the original waypoints among the interpolated points. |
| Pose filter | Smooth position with an exponential moving average using α = 0.85. Update heading via the shortest angular difference to handle the ±π boundary. |
| AutoTune | Run a grid of settings, log each trial and select a configuration by measured route completion and tracking performance. |

## How the standalone simulation differs from the lab system

In the lab, MQTT connected the fleet manager, motion controller and robot interface. The controller received VDA 5050 orders and pose updates, sent velocity commands to the robot and reported order progress to the fleet manager. The lab software also used a local MQTT broker for simulation runs. Here, `demo.py` runs the full experiment in one Python process with NumPy and Matplotlib.

| Area | Lab system | Standalone simulation and rationale |
|---|---|---|
| VDA 5050 and MQTT | The integration layer read route nodes from incoming orders, processed pose messages, sent velocity commands and reported progress against the order. These interfaces connected the controller to the physical AGV and the fleet manager. | Each example route starts as an ordered list of waypoints. The simulator feeds pose samples to the controller and applies its velocity commands directly to the model. With route data, pose samples and commands passed in memory, a broker, message schemas and topic configuration would add setup without changing the tracking experiment. |
| Fleet management and routes | The fleet-management exercises used a map graph and A* to plan routes. The motion controller received routes as orders with node IDs, updates and actions. | Three synthetic waypoint routes are defined in `demo.py`. Fixed routes give every set of gains the same reference and let the experiment focus on trajectory generation and tracking. Task assignment, route updates and node actions are outside that experiment's scope. |
| Robot and pose input | The controller consumed incoming pose messages and decoded heading from either an angle or a quaternion before filtering. The robot interface exposed velocity commands and safety states. | A fixed-step differential-drive model updates the simulated pose with linear and angular speed and acceleration limits. Seeded noise supplies the pose observations. This provides a repeatable input for testing the filter and gives a known simulated pose for measuring error. |
| Trajectory following | The shared PID v2 controller advanced through sampled targets. Heading error drove steering, and the distance to the next required stop and the heading error both limited travel speed. | The demo projects the estimated position onto the sampled path, selects a target a fixed distance ahead along the path, and steers toward it with PD control. Speed decreases with heading error and near the final waypoint. This keeps the controller self-contained and gives the tuning example three parameters to vary. |
| AutoTune and logs | The lab tuner wrote a PID configuration, launched a controller process, published an order over MQTT and scored the resulting CSV log. A later version ran trials in parallel. | The demo calls the simulator directly for each setting and writes a trial table plus traces for the evaluation runs. A small grid and fixed routes make the experiment repeatable from one command, with the scores available for inspection. |

The tracking error used for tuning also changed. The lab logged the distance from the filtered position to the current target sample at each control step. The demo logs target distance and scores the geometric cross-track distance from the simulated position to the nearest segment of the sampled reference. For a given route, every run uses that same reference, even as the tuning grid varies how far ahead the controller targets.

## Held-out route

The grid evaluates 27 combinations of proportional steering gain, derivative steering gain and lookahead distance on two tuning routes. Completed routes rank first, then a score rewards path progress and waypoint coverage and penalizes cross-track error, duration and speed variation. The third route is used for evaluation after selection. Each comparison uses the same initial conditions and pose-noise seed.

| Configuration | Mean cross-track error | Final position error | Time | Waypoints reached |
|---|---:|---:|---:|---:|
| Baseline with filtered pose | 3.05 cm | 1.82 cm | 39.3 s | 6/6 |
| Tuned with filtered pose | **0.99 cm** | **1.60 cm** | 39.9 s | 6/6 |
| Tuned with raw pose | 1.12 cm | 4.32 cm | 39.8 s | 6/6 |

A waypoint counts when the simulated robot is within 10 cm of it, including the start. Completion requires the robot to reach the final 5 cm, near the end of the reference arc, at a speed of at most 0.015 m/s. The filtered estimate trades noise for lag. In the tuned run, its position RMSE was 10.73 cm, compared with 2.56 cm for the raw observations, while the controller's tracking error remained low.

The results and traces under `results/` come from this simulation with a fixed route and noise seed. To regenerate them in place, run `python demo.py --output-dir results`.

## Run locally

```powershell
python -m pip install -r requirements.txt
python demo.py
```

By default the command writes the plot, reference points, trial table, metrics and per-step traces to `runs/demo/`. Use `--output-dir PATH` to change the destination.

- [Simulation metrics, routes and selected gains](results/metrics.json)
- [Grid-search results](results/tuning_trials.csv)
- [Bézier reference and waypoint flags](results/reference.csv)
