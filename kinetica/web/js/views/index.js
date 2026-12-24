// The tabs, in their order. Each is one file with {id, label, width: of its menu (px of the design), make(ctx)}, and make gives
//   menu   what stands in the panel on the left
//   node   the view between the two side panels
//   slot   the empty node in it where the arm goes: there is one stage, and it moves from tab to tab
//   show(), hide(), step(what bus "step" gives), replay(the replay or null: at a change, and when the tab opens), go(what): all
//   optional; step runs only while the tab is open
// ctx is {stage, replay(id), tabs, punches, poses}. To add a tab, write its file and put it in this list.
import { main } from "./main.js";
import { motors } from "./motors.js";
import { power } from "./power.js";
import { heat } from "./heat.js";
import { hits } from "./hits.js";
import { setup } from "./setup.js";

export const VIEWS = [main, motors, power, heat, hits, setup];
