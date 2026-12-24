"""What a strike will give, before it is thrown: a second arm that nobody sees throws it first.

    s = Stage(params)
    s.gives(q, solution, pad, uv, limits, n)       {"force", "depth"}, or None if it did not land
    s.throws(name, kind, pad, limits)              the same for a named punch from guard, {"force": None, "why"} where it misses.
                                                   pad None: it follows the punch

The planner's rollouts leave out the aiming in flight, and some strikes gain a good deal by that. So the strike is played in
full, from the draw back to the end of the blow, on an engine of its own with the same parameters: some 0.1 s on one core. n: the how
manyth time this strike is thrown, each with other sensor noise, which moves the force of a throw a little, so the engine asks for a
few. Runs in the engine's second helper process (engine/worker.py) while the arm is idle. Every number is simulated.
"""
from __future__ import annotations

from ..physics.params import Params
from .board import NOISE

LASTS = 0.25               # s from contact: a fist that is still in the pad then only presses, the peak is over
LONGEST = 1.5              # s
APART = 1711               # steps of noise from one throw to the next


class _Nobody:
    """A helper that never answers: everything the strike needs is there already."""
    ready, alive, pid, pending = True, True, None, {}

    def ask(self, *_a, **_k) -> int:
        return 0

    def setup(self, _p) -> None:
        pass

    def poll(self) -> list:
        return []

    close = poll


class Stage:
    def __init__(self, params: dict):
        from .engine import Engine
        p = Params.load()
        p.apply(params)
        self.e = e = Engine(p, background=False)
        e._helpers = (_Nobody(), _Nobody())
        e._prepare = lambda: None

    def gives(self, q, solution, pad, uv, limits: dict, n: int = 0) -> dict | None:
        e = self.e
        e.auto_place = False
        e.restore({"q": list(q), "limits": limits, "winding": [e.ambient] * 4, "case": [e.ambient] * 4})
        e.loop._i = n * APART % NOISE
        e._place(pad)
        e.hits.clear()
        e.touch = None
        e._ones.clear()
        e._ones[(*e._strike_key(e.q, pad, uv), 1.0)] = solution
        e.command({"type": "strike", "uv": list(uv)})
        return self._watch()

    def throws(self, name: str, kind: str, pad, limits: dict, locks: dict | None = None) -> dict:
        """The numbers of a named punch, thrown from guard by a cool arm. locks: {joint: rad} of the motors that stand."""
        e = self.e
        e.restore({"locks": locks or {}})
        e.restore({"q": list(e.poses["guard"]), "limits": limits, "winding": [e.ambient] * 4, "case": [e.ambient] * 4})
        e.command({"type": "pad", "kind": kind, "reset": True, "auto": True})
        if pad is not None:
            e.auto_place = False
            e._place(pad)
        e.hits.clear()
        e.touch = None
        told = e._event_no
        e.command({"type": "punch", "name": name})
        got = self._watch()
        if got is None:
            said = [x["text"] for x in e.events if x["n"] > told and x["type"] in ("miss", "blocked")]
            return {"force": None, "why": said[-1] if said else "Missed"}
        return got

    def _watch(self) -> dict | None:
        e = self.e
        t0, blow = e.t, None
        while e.t - t0 < LONGEST and (blow is None or blow["t_off"] is None and e.t - blow["t"] < LASTS) and (blow is not None or e.seq is not None or e.t - t0 < 0.02):
            e.step(e.every)
            blow = blow or e.touch                           # it goes on being written while the fist is in the pad. The way back may brush the pad and begin another
        e.take_hits()
        return {"force": blow["force"], "depth": blow["depth"]} if blow else None
