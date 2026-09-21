"""Replay-only switch.

Set ``RUL_REPLAY_ONLY=1`` to serve nothing but the recorded runs under
``runs/``. Each recorded run already carries its frames, its detected drops and
the integrated-gradients explanations, so replay needs no model, no checkpoint
and no dataset — and therefore no PyTorch. That is what lets the public demo
run in a ~200 MB container instead of a ~2,5 GB one.

In this mode the server skips model preloading, refuses the live streaming and
recording actions, and tolerates a missing checkpoint when describing a
dataset. Unset (the default, as on the laptop), everything behaves as before.
"""

from __future__ import annotations

import os

_FALSY = {"", "0", "false", "no", "off"}

REPLAY_ONLY: bool = os.environ.get("RUL_REPLAY_ONLY", "").strip().lower() not in _FALSY
