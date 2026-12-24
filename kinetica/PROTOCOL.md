# Kinetica protocol

The contract between the window (`kinetica/web`) and the server (`kinetica/server`). Every number is simulated. SI units, angles in rad unless a name says `deg`. World frame: origin at the shoulder centre, x right, y forward, z up, metres. Quaternions are w x y z.

## Access

- Host must be `127.0.0.1` or `localhost`. An `Origin` header must be the server's own.
- Writes (POST, DELETE) and socket commands need the launch key. The window gets it as a cookie from `/?key=...`; scripts send `X-Kinetica-Key`.
- POST bodies are JSON objects with `Content-Type: application/json`. Send `{}` when there is nothing to say.
- An error is `{"error": "why", ...}` with status 400, 403, 404, 409, 415, 500 or 503.

## Socket: `/ws`

Binary messages are frames. Text messages are JSON with a `type`. A slow window misses frames, never messages. Without the key a socket only watches.

### Frame (little-endian, about 60 a second)

| Offset | Name | Type | Unit | Meaning |
| --- | --- | --- | --- | --- |
| 0 | `version` | u8 |  | 7 |
| 1 | `n_bodies` | u8 |  | rows of bodies at the end |
| 2 | `state` | u8 |  | index into states |
| 3 | `flags` | u8 |  | bit 0 contact, 1 stalled, 2 plan_ready, 3 auto_place, 4 goal_is_far (gap over 5 mm), 5 out_of_reach (the middle of the pad), 6 swinging (the heavy bag is not at rest: forecasts are for one that is) |
| 4 | `n` | u32 |  | frame number |
| 8 | `t` | f64 | s | simulated time |
| 16 | `ack` | u32 |  | n of the newest command applied |
| 20 | `event_no` | u32 |  | number of the newest event |
| 24 | `hits` | u32 |  | id of the newest hit |
| 28 | `limiter` | u8 x 4 |  | per joint, index into limiters |
| 32 | `limited_joint` | u8 |  | the joint held back most, 255: Free |
| 33 | `push_by` | u8 |  | the joint that limits push, 255: none |
| 34 | `pad_kind` | u8 |  | index into pad_kinds |
| 35 | `mode` | u8 |  | index into modes |
| 36 | `strike` | u8 |  | index into strikes: what is being thrown |
| 37 | `waiting` | u8 |  | strikes that wait their turn |
| 38 | `spare` | u8 x 2 |  | 0: what follows stays at offsets that go by four |
| 40 | `real` | f32 |  | true speed over the speed asked for, show it below 0.95 |
| 44 | `q` | f32 x 4 | rad | joint angles |
| 60 | `w` | f32 x 4 | rad/s | joint speeds |
| 76 | `torque` | f32 x 4 | N.m | motor torque at the output |
| 92 | `torque_limit` | f32 x 4 | N.m | torque available now |
| 108 | `winding` | f32 x 4 | degC | winding temperature |
| 124 | `case` | f32 x 4 | degC | case temperature |
| 140 | `fist` | f32 x 3 | m | fist centre |
| 152 | `elbow` | f32 x 3 | m | elbow centre |
| 164 | `goal` | f32 x 3 | m | fist goal |
| 176 | `gap` | f32 | m | how far short of the goal the arm stays |
| 180 | `swivel` | f32 | rad | elbow swivel |
| 184 | `speed` | f32 | m/s | fist speed |
| 188 | `power` | f32 | W | from the supply |
| 192 | `current` | f32 | A | from the supply |
| 196 | `bus_v` | f32 | V | bus voltage |
| 200 | `cap_w` | f32 | W | power limit in force, NaN: none |
| 204 | `push` | f32 | N | static push available into the pad, NaN: no joint resists |
| 208 | `force` | f32 | N | of the fist on the pad |
| 212 | `depth` | f32 | m | into the pad |
| 216 | `pad_pos` | f32 x 3 | m | centre of the face |
| 228 | `pad_normal` | f32 x 3 |  | out of the face |
| 240 | `pad_turn` | f32 | rad | about the vertical |
| 244 | `pad_tilt` | f32 | rad | positive: faces up |
| 248 | `pad_half` | f32 | m | half the side of the face |
| 252 | `expect` | f32 | N | what a strike on the pad's middle is worked out to give, NaN: not worked out yet |
| 256 | `expect_depth` | f32 | m | and its stopping distance, about |
| 260 | `aim_force` | f32 | N | the same for the spot of the last aim command, NaN: not worked out yet, or no spot |
| 264 | `aim_depth` | f32 | m | and its stopping distance, about |
| 268 | `expect_low` | f32 | N | how little the strike on the middle may give, by what is not known of the arm |
| 272 | `expect_high` | f32 | N | and how much |
| 276 | `aim_low` | f32 | N | the same for aim_force |
| 280 | `aim_high` | f32 | N |  |
| 284 | `bodies` | f32 x 7 x n_bodies | m | position and quaternion per body, in the order of the scene's bodies |

`n_bodies` is 5, or 6 with the heavy bag. The same table is in `hello.layout`, and the index lists (`states`, `limiters`, `strikes`, `pad_kinds`, `modes`, `joints`) in `hello.tables`. Read offsets from the layout: another version may have the fields elsewhere. `state`: follow (normal), ready (working out a strike, or drawing back for Hit pad), strike (a throw, a named punch's pull-back included, and Strike for as long as it pushes), trip (coasting, back by itself after `engine.recover_time`).
`tables.strikes`: none, strike (Hit pad), press (Strike), jab, straight, hook, uppercut, overhand, body, bodyhook, hammer. Read the numbers behind the names from the table.

- `gap`: the goal is out of reach, the post is in the way, or the hand is past the pad's face and the fist presses on it. After `release` the goal becomes the place the fist has, so no gap is left.
- `limited_joint`: of the joints that something limits now, the one that gives the most driving power (standing still: the one nearest its torque limit). The same rule as a hit's `limited_by`.
- Flag `swinging`: the heavy bag is not at rest. `expect` and `aim_force` are for one that is, so mark them as unsure. The strike itself is aimed at where the bag's face will be, and `land` and `miss` are measured from where it is.
- `expect_low` to `aim_high`: the force of a forecast is not known better than this. Until that has been worked out for the strike itself it is a rule (`strike.forecast_low`, `strike.forecast_high`).
- `stalled`: something holds the arm, or there is no way to the goal round the post or the pad. It waits there and takes the next goal.
- The pad is solid for a hand as well. A drag that passes the pad's face, from in front, presses: with a force along the pad's normal that grows with the distance, up to what the motors have (`push`), the fist held where it is on the face. A drag from one side of the pad to another gets the arm led round it. A goal inside the pad reached from its side or back leaves the fist beside the pad, not pushing, with a `gap` and the event "Pad in the way"; so does a goal beside the pad where the forearm or the elbow would have to be in it and no other elbow position helps.
- `torque`, `torque_limit`: a joint turned faster than the bus voltage can hold off brakes by itself, whatever is asked. `torque` is then against the motion and may be larger than `torque_limit`, and the joint's limiter says speed.
- `q` past a joint's range: the software ranges are not stops. Where the arm's own parts meet (`contact.*` in the parameters) the joint stops.
- `plan_ready`: the strike on the pad's middle is worked out already. Only a hint: a click works at any time, on any spot.
- The limiter says supply when the supply's own limit holds a motor back, and also when the controller's power budget (`limits.budget`) does.
- Hit pad and most punches first draw the fist back, so contact comes some tenths of a second after the click. The `hit` message follows contact.
- Planning takes the arm's time: `punch.plan_time` for a named punch or Strike, `strike.plan_time` for a new strike, `strike.quick_time` to fit one that is known for this pad to another spot, nothing when it is ready. Until then the arm goes on as it was, so a click on a pad that has just been moved shows its first motion that much later. A slower computer on the arm needs more of it.
- Standing still, the arm trembles a little: the assumed noise of the motors' own sensors (`sensor.*`). It is drawn from a seed, so a run repeats.
- Beside its face the pad is a box with sides and a back (`targets.json`, `thickness`). A fist that comes in from the side is pushed out again and makes no hit. The forearm and the elbow push on the pad too. Their push is not in the frame's `force`: it is `forearm_force` of a hit and the channel `target.forearm`.

### Messages from the server

| type | Fields |
| --- | --- |
| `hello` | first message: `version, key` (may command), `frame_version, layout, tables, engine, limits, pad` |
| `engine` | `state` (starting, running, restarting), `restarts, reason` |
| `hit` | `hit`: the numbers, soon after contact (`engine.result_delay`). `gone`: ids of older hits that are kept no longer |
| `hit_ready` | `id, ready, hit`: the channels can be fetched, a moment after the capture ends (`engine.capture_after`). `ready` false: the channels were lost |
| `hits` | the saved or listed hits changed: get `/api/hits` |
| `event` | `event {n, t, type, text}`. Types: trip, back, miss ("Missed", "Out of reach", and of the named punches and Strike "Too far for a full punch", "Pad faces the wrong way", "Not enough torque", "Too fast to turn"; but for the torque the punch was thrown all the same), soft ("Too far for a full punch": it lands, as fast as that pad can still stop it), blocked ("Post in the way", "Pad in the way"), recovered, rebuilt, full (more hits asked for than may wait, `strike.queue`), slow (no compiler, strikes take a second or more to plan), error |
| `limits` | `limits, custom` (the last Custom settings) |
| `pad` | `pad {kind, pos, normal, turn, tilt, half_size, auto}`, at most 10 a second. Draw from the frame |
| `scene` | `bodies` (names): the bodies changed, get `/api/scene`. Also sent after a parameter change and a change of fist |
| `params` | `changed {key: value}` |
| `fist` | `fist, mass` (kg): another fist is on the arm. `params` and `scene` come with it |
| `speed` | `value` |
| `details` | `t, channels {name: value}, time_to_limit {joint: s or null}`. Null: at the present heat it never gets there |
| `locks` | `locks {joint: rad}`: the motors that are locked, whenever that changes. In `/api/state` as well |
| `punch_ahead` | `punches {punch: {force, depth}}`: what each named punch will give, known before it is thrown: `force` N and the `depth` m that goes with it, or `force` null and `why`, the event's text, where it misses this pad. For the pad as it is (with `auto` on, each punch's own place) and the limits now, from guard, with cool motors, by a second arm nobody sees. Sent whenever something of it changes: empty after the pad, the limits or the arm has changed, then punch by punch once the arm has stood still for `punch.rehearse_after`. The last one is in `/api/state` as well |
| `notice` | `text` |
| `reply` | `id, command, ok, error?`, and what the command returns |

### Commands

`{"type": ..., ...}`. Optional on each: `id` (string or number) asks for a `reply`; `n` (counting number) comes back as the frame's `ack`. A command that fails always gets a `reply`.

| type | Fields |
| --- | --- |
| `goal` | `pos [x, y, z], swivel?, drag?`. While dragging send `drag: true` at 60 to 120 Hz: a fast drag at the pad becomes a strike. Goals that were held up and arrive together count as one, the last |
| `release` | the drag is over. A fast drag that is held in the pad hits once and then presses |
| `jog` | `v [x, y, z]`, 1 is `follow.jog_speed`, zeros stop |
| `swivel` | `value` or `delta` |
| `lock` | `joint` (pitch, abduction, rotation, elbow or all), `on` (true or false): the motor holds the angle it has until it is let go, and the arm is moved with the others alone. Answers `locks {joint: rad}`. `reset` lets all of them go |
| `pose` | `name` (guard, rest, reach) or `q [4]` |
| `aim` | `uv [u, v]` or nothing: the spot the pointer rests on. While the arm is idle the strike there is worked out and `aim_force` and `aim_depth` say what it will give |
| `strike` | Hit pad: `pos [x, y, z]` or `uv [u, v]` (m from the face's centre) or nothing: the centre |
| `punch` | `name`, from the list in `/api/state`. One movement from wherever the arm is and however it moves: pull-back, throw, blow, straight back to guard. With `auto` on the pad goes to this punch's place, as soon as the arm is clear of it. Off, the punch is fitted to the pad where it stands, or an event says why not: miss "Out of reach", "Too far for a full punch", "Pad faces the wrong way", "Not enough torque" or "Too fast to turn", blocked "Pad in the way". A pad moved or changed while a punch is on stays as it was put: the punch is fitted to it if there is still time, and ends where the pad is taken away. On a heavy bag that has swung out of its reach a punch waits for it to come back (`punch.bag_wait`), `state` ready. `name: "press"` is a tap on Strike, so Repeat can send it like any other |
| `press` | Strike: `down`. true when the button goes down, false when it is let go; left out: a tap. Straight at the pad with everything, at the spot the fist is in front of, or the middle where it is off the face (nearer the shoulder where the arm would be all but straight there; the hit's `aim` says where). A tap hits once and goes back to where the arm was, every joint of it. While it is down the arm pushes with all it has, `state` strike, `strike` press, `force` what it pushes with. Let go before the blow: it still lands, then goes back. It does not move the pad. A new goal, pose or jog takes the arm out of it. When the socket that pressed it closes, the server lets go |
| `pad` | `kind?` (firm, soft, bag, none), `pos?`, `normal?` or `turn?, tilt?`, `auto?`, `reset?`. Placing it by hand turns `auto` off |
| `limits` | `mode?` (unlimited, real, custom) and any of `max_power` W, `max_current` A, `budget` W (null: off), `torque` %, `sag`, `overload`, `heat_cutoff`. Changing a field makes the mode custom. Custom chosen from Real supply starts from the real supply's limits, otherwise from the last custom ones |
| `cool` | all temperatures to room temperature. Ends a trip for heat at once |
| `speed` | `value`: 1, 0.25, 0.1 or 0.02 |
| `details` | `hz` 0 to 10: how often `details` come to this socket, at least |
| `reset` | pad and temperatures to the start, the heavy bag still, waiting strikes dropped, and the arm goes to guard by its own motors |

## HTTP

| Address | Answer |
| --- | --- |
| `GET /api/state` | everything a window needs once: `version, key, engine, tables, layout, power, pads, fist, fists, mass, speed, speeds, punches, punch_ahead, poses, params_changed, reach` (m), `heat` (thresholds, degC), `ui, notices, live, saved` (hits) |
| `GET /api/scene` | `bodies [{name, parent, joint, mass, com, shapes}]`, `joints [{name, body, axis, pos, range, color}]`, `parts [{name, body, mass, pos}]` (what the bodies are made of), `fist {name, mass, body, pos, radius}` (the fitted one), `target, dt, fist_choice, meshes {body: [mesh]}, mesh_info` |
| `GET /api/channels` | `groups, channels [{name, unit, label, group, joint}], limited_codes, supply_state_codes` |
| `GET /api/params?q=words` | `entries [{key, group, label, value, default, unit, source, note, min, max, low, high, choices, type, used}], groups, changed, presets`. `low`, `high`: where the true value may plausibly lie, for what nobody has measured, else null. `source`: spec, manual, supplier, cad or assumed. `used` false: changing it does nothing now, because the other table of masses or the other fist is in force (`mass.source`, `fist.fitted`) |
| `POST /api/params` | `{reset: [keys] or "all", preset: name, set: {key: value}}`, in that order, all or nothing. Answers as GET, with `seconds`. A refusal names the `key`. The arm is rebuilt where it is and goes on moving as it moved; a strike in flight is given up. "all" leaves the fitted fist |
| `GET, POST /api/power` | `limits, custom, modes, fields [{name, label, type, unit, min, max, suggest, off}]`. POST takes the `limits` command's fields |
| `GET, POST /api/pad` | `pad, kinds`. POST takes the `pad` command's fields |
| `GET, POST /api/fist` | `fist, fists [{name, label, mass, parts}], mass` (kg, the fitted one). POST `{name}` puts the other fist on: its own mass, balance and landing spots, so speed and force change with it. It is the parameter `fist.fitted`, applied as any parameter |
| `GET /api/motors` | `v` (V, the supply as set), `speed` [rad/s], `joints {joint: {torque: [N.m], limit}}`: the most torque each motor can give at each speed at that voltage and 25 degC, from the simulation's own motor. Speed is positive when the torque drives the motion, negative when it brakes. `limit`: the joint's own torque limit, N.m, which holds as well. Changes with the parameters |
| `GET /api/punches` | `punches [{name, label, group, about, hold, pulls_back, back, hit, fist, normal}]`, the list of `/api/state`, in the order to show it: Strike first. `group`: Basic, Head, Body, Other. `about`: what it is, for the tooltip. `hold` true: send `press` with `down` instead of `punch`. `back`, `hit`: the pull-back and impact pose, deg, null for none. `fist` m, `normal`: where it lands and which way its pad faces with Pad follows punch on, the same for both fists; null for Strike, which takes the pad as it stands |
| `GET, POST /api/ui` | the window's own settings. POST merges, null removes. Use this, not localStorage: the port changes at every launch. `sizes`: {handle: share}, the panels as dragged, each a share of the space it divides |
| `GET /api/hits` | `live, saved`, newest first |
| `GET /api/hits/<id>` | `hit, rows, dt, t0, t1, events, bodies, channels, target, params_changed, created, versions` |
| `GET /api/hits/<id>/data?channels=a,b&poses=true&rate=240` | binary, below. `channels=all` for every one. No `rate`: every row |
| `GET /api/hits/<id>/export.csv?channels=&rate=&second=<id>` | download; line 1 says SIMULATED, Kinetica, and the conditions. `second`: both hits in one file, named in the first column |
| `GET /api/hits/<id>/export.json?second=<id>` | download; two hits: `{hits: [...]}` |
| `POST /api/hits/<id>/save` | `{label?}`. Answers the saved hit, with its new id |
| `POST /api/hits/<id>/label` | `{label}`, saved hits |
| `DELETE /api/hits/<id>` | `deleted` |

A hit of this session has a number as id, a saved one its folder name; both work everywhere above. The last `engine.hits_kept` punches and pad hits are kept, and beside them the last 16 drags and pushes. A request for a hit that has only just landed waits for its channels.

**Meshes.** `{name, url, tool, joint, kind, color, metallic, roughness, triangles, ...}`. Vertices are in the body's own frame in metres: put them under the body's pose with no offset. Normals are included. Show a mesh when `tool` is null or equals `fist_choice`. `joint` is set on motors: tint those by winding temperature.

**Hit numbers.** `id, t` (contact), `name` (Hit, Drag, Push, Strike or the punch's label), `source` (strike, drag, press or the punch's name; a saved hit may have one that is not in the list any more), `force` N, `speed` and `speed_normal` m/s, `depth` m (the stopping distance), `power` W peak, `push` N, `push_by, impulse` N.s, `contact_time` s, `t_force` s after contact, `time_to_land` s (from the first motion of the throw, the pull-back of a named punch included), `run_up` m (from where the fist was when the strike was thrown to where it landed, null for a drag: a longer one makes up for less power), `effective_mass` kg, `land` and `aim` [u, v] m, `miss` m, `predicted_force` N and `predicted_range [low, high]` (null for named punches and Strike: what is known of those beforehand is in `punch_ahead`), `forearm_force` N (the most the forearm and elbow pushed at once; `force` is the fist's alone), `forearm_first` (true: they touched the pad before the fist, so the blow was not a clean one), `q, w, fist, limited_by {joint, limiter, share, label, joints: {joint: {limiter: share}}} (shares of the punch's driving work, all of them together are 1; for a push, of its torque. The main joint is the one that gave the most under any limit: `share` is that sum, `limiter` its largest part), limits, pad_kind, pad, heat` {joint: J}, `winding` {joint: degC}, `params_changed, ready, saved`. With the channels: `tau_gear_peak, stress_peak` (at the corner of the bars), `mount_moment_peak` (bending at the mount's motor face). `separated` false: the fist was still on the pad when the first numbers were made; every number is then put right when the channels come (`hit_ready`), and it stays false if the fist never left within the capture. A drag that pressed on instead of hitting has the name Push, `pressed` true, and its numbers come once the force has settled. `label` once saved with one.

**Hit data.** u32 header length, header JSON (`rows, channels, units, bodies`, padded with spaces to 4 bytes), then f32: `t[rows]` (s from contact), each channel `[rows]`, then poses `[rows][bodies][7]`. Rows are picked, not interpolated: a low `rate` can miss a force peak, so plot forces at full rate. `target.friction` and `target.forearm` (N) are the friction at the face and the push of forearm and elbow. The loads inside the arm, plain figures with no limit beside them: `j.<joint>.m_flange`, `limb.<bar>.m_bend`, `.stress` and `.twist`, `mount.f`, `mount.m`, `post_base.m` and `.twist`, `j.<joint>.tau_gear`. While parts of the arm push on each other or on the post they rest on an assumed contact stiffness. The channel `j.<joint>.limited` uses `limited_codes` from `/api/channels`, not the frame's `limiters`.

## Words for the tooltips

What the figures stand on, for the window to say where it shows them. All of it is assumed unless the parameter says otherwise.

| Where | Say |
| --- | --- |
| Real supply | A supply with limits of its own (`supply.*`), and a power budget (`power.budget_real`) that the controller works out once per cycle. It is what the firmware aims at and not a stop: a blow goes over it for a moment. The budget is an assumption about firmware. Without one, several motors that start at once may draw more than the supply gives, and the bus collapses |
| Miss | The arm's masses are taken as known (`control.model_error` makes the controller wrong about them). An error in them moves every landing, and a few strikes much more than the others |
| Expected force | About: the range comes with it and is worked out for that strike from the motors' efficiency, friction, rotor inertia and rate, the pad's friction and the arm's masses, none of them measured. Once the strike has been rehearsed the force is that of the rehearsals, and the range is wider where they lie apart. The pad is taken as it is set |
| Hit, `forearm_force` above 0 | The forearm took part of the blow, beside the fist's own force |
| A named punch | A form chosen from what was measured on boxers, thrown as fast as the motors and the power allow. That a controller can do it is an assumption |

## What a window has to do for the punches

- Build the list from `punches` in `/api/state`, by `group`, in its order. No name is fixed in the window: a style added to `config/strikes.json` shows up by itself.
- Strike is a button that is held: pointer down sends `{"type": "press", "down": true}`, pointer up, cancel, lost capture and the window losing focus send `{"type": "press", "down": false}`. A quick click is a tap by itself. While `frame.strike` is press and `contact` is on, Force on pad is what it pushes with.
- Hit pad and Strike are two things: `strike` in the table is Hit pad, `press` is Strike.
- A name that a window has stored may be gone from the list: a Repeat or a key that has it falls back to another.
- Repeat: `{"type": "punch", "name": ...}` for all of them, press included.
- Settings: `strike.inside` and `strike.press_force` belong to Strike, the group `punch` to the named ones.
- The arm is on its way while the pad still has to follow.
- What a punch will give is known before it is thrown, from `punch_ahead` (message and `/api/state`): say it in the tooltip, about, and with its stopping distance. Nothing is there yet for the first seconds after a change: say nothing then.
- Where `punch_ahead` has `force` null, that punch misses this pad. Say so beside its name and put `why` in its tooltip, but leave it clickable: it is thrown all the same. The swings (hook, uppercut and the like) say "Pad faces the wrong way" at a pad that faces the arm. Turning the pad (`turn`, `tilt`) or Pad follows punch puts that right.
- Event texts to show at the pad: "Too far for a full punch" (type soft), "Pad faces the wrong way", "Out of reach", "Not enough torque" (a very low torque or power setting, or hot motors on the real supply), "Too fast to turn".

Parameter groups of the control loop: `board` (the loop of the controller board, once per `engine.control_every`), `sensor` (what the motors report), `punch` (how a path is made of a punch's form, and timed), `pad` (friction, elbow). The thickness of a pad belongs to the pad (`targets.json`).

## When the engine fails

`engine` says restarting, then running, normally within 1 s, at the last pose and moving as it moved then, with the same pad, limits, parameters and temperatures. Commands sent meanwhile may be lost. A second failure within 5 s starts from guard, a third with factory settings (a `notice` says so; the saved settings are not touched). Hits stay.
