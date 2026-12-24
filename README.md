# Kinetica

A live simulation of a boxing robot arm with four motors. Drag the fist, throw a punch, and see what it gave and what held it back: torque, speed, power, voltage and heat, for every motor.

![Kinetica](docs/kinetica.png)

The arm in this repository is a placeholder. Its lengths, weights, motors and power supply are made up, and its parts are plain cylinders and boxes. [Put your own arm in](#your-own-arm) to simulate a real one. Every number is simulated.

## Start

Python 3.12 or newer, and `gcc` on the PATH for quick planning (it runs without, slower).

```bash
pip install -r requirements.txt
python -m kinetica                 # in its own window
python -m kinetica --browser       # in the browser
```

## What it does

- **Drag the fist** and the arm follows by inverse kinematics, round the post and round the pad.
- **Throw punches**: jab, straight, hook, uppercut, overhand, body straight, body hook, hammer fist. Each has a form of its own, timed so that at every moment one motor is at its limit.
- **Hit a pad or a heavy bag** wherever you put it. A punch that cannot land is thrown all the same, and says why it missed.
- **Push** the pad and read the force while you do.
- **Lock motors** one by one. The arm then moves with the others as if a locked one were a fixed joint.
- **Limit the power**: unlimited, a real supply with sag and overload, or your own limits.
- **Look closer**: replay, comparison of hits, plots of more than a hundred channels, CSV, JSON and video.

`?` in the window lists the keys.

## Your own arm

1. `kinetica/config/arm.toml`: lengths, motors, supply, wiring, limits. Every entry has a unit and a source.
2. `kinetica/config/motor_curve.json`: your motor's torque against speed.
3. `kinetica/tools/placeholders.py`: the parts as simple solids with a weight each. `python -m kinetica.tools.placeholders` makes the shapes and the masses from them. To show real CAD, put your own GLB files in `kinetica/assets/` in the same way.
4. `kinetica/config/strikes.json`: the form of each punch, in degrees. `python -m kinetica.tools.film` draws a sheet of each, and `python -m kinetica.tools.table` lists speed, force and landing.

The joints are, in this order: shoulder pitch, shoulder abduction, upper arm rotation, elbow.

## How it works

| Folder | What |
| --- | --- |
| `kinetica/physics/` | Motors, supply, heat, contact and the arm as a [MuJoCo](https://mujoco.org) model, with a fine-step reference runner |
| `kinetica/engine/` | The live loop at 4 kHz: following, planning, timing, punches, limits. `roll.c` is its quick part, with the same in NumPy |
| `kinetica/server/` | FastAPI and one WebSocket. [`PROTOCOL.md`](kinetica/PROTOCOL.md) describes it |
| `kinetica/web/` | The window: plain JavaScript modules and three.js, no build step |

The arm is moved the way a real one would have to be: a controller board reads angles and speeds with noise and delay, keeps its own picture of the arm, and sends every motor an angle, a speed, gains and a torque.

```bash
python -m pytest kinetica/tests -q
```

## Licence

[MIT](LICENSE). three.js and uPlot in `kinetica/web/vendor/` have their own MIT licences.
