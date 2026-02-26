# Modified: 2026-02-25 01:57:13 +0300
"""Gymnasium wrappers for SUMO-RL environments."""

from __future__ import annotations

import copy

import gymnasium as gym


class AutoCycleUncontrolledWrapper(gym.Wrapper):
    """Restore default SUMO cycling programs for uncontrolled traffic lights.

    In sumo-rl's ``single_agent=True`` mode, only the first traffic signal
    (``ts_ids[0]``) receives actions from the RL agent.  However,
    ``TrafficSignal._build_phases()`` replaces *every* TLS's program with a
    manual-control program during ``reset()``.  Without intervention the
    uncontrolled TLS are frozen on their initial phase forever.

    This wrapper captures each TLS's original SUMO program (loaded from the
    ``.net.xml``) right after SUMO starts, then restores those programs for
    every TLS **except** the RL-controlled one after each ``reset()``.  The
    uncontrolled intersections then cycle green/yellow/red automatically via
    SUMO's built-in signal programs.

    No ``step()`` override is needed — SUMO runs the restored programs on
    its own during simulation steps.
    """

    def __init__(self, env: gym.Env, controlled_ts_id: str | None = None) -> None:
        super().__init__(env)
        self._original_programs: dict[str, object] = {}
        self._original_program_ids: dict[str, str] = {}
        self._controlled_ts: str | None = controlled_ts_id

        # Access the raw sumo-rl SumoEnvironment
        uw = env.unwrapped

        # Monkey-patch _start_simulation so we can capture the original TLS
        # programs right after SUMO starts but BEFORE TrafficSignal.__init__
        # calls _build_phases() and replaces them.
        original_start = uw._start_simulation
        wrapper_ref = self

        def _patched_start() -> None:
            original_start()
            if self._controlled_ts is not None and self._controlled_ts not in uw.ts_ids:
                raise ValueError(
                    f"controlled_ts_id '{self._controlled_ts}' not found in "
                    f"network TLS ids: {uw.ts_ids}"
                )

            if self._controlled_ts is not None and self._controlled_ts in uw.ts_ids:
                # sumo-rl single_agent=True always controls ts_ids[0]
                # Reorder so the chosen TLS becomes the controlled one.
                ordered = [ts for ts in uw.ts_ids if ts != self._controlled_ts]
                uw.ts_ids = [self._controlled_ts, *ordered]

            # Save a deep copy of each TLS's original program logic
            for ts_id in uw.ts_ids:
                programs = uw.sumo.trafficlight.getAllProgramLogics(ts_id)
                wrapper_ref._original_programs[ts_id] = copy.deepcopy(programs[0])
                wrapper_ref._original_program_ids[ts_id] = uw.sumo.trafficlight.getProgram(ts_id)
            if wrapper_ref._controlled_ts is None:
                wrapper_ref._controlled_ts = uw.ts_ids[0]

        uw._start_simulation = _patched_start

    def reset(self, **kwargs):  # type: ignore[override]
        """Reset the environment and restore default programs for uncontrolled TLS."""
        obs, info = self.env.reset(**kwargs)

        # Restore original cycling programs for every TLS that the RL agent
        # does NOT control.  This undoes _build_phases()'s setProgramLogic
        # for those intersections.
        #
        # setRedYellowGreenState() places TLS under manual control; restoring
        # only logic is not sufficient. setProgram() is required to resume
        # automatic cycling under the original program.
        uw = self.env.unwrapped
        for ts_id in uw.ts_ids:
            if ts_id != self._controlled_ts:
                logic = self._original_programs.get(ts_id)
                if logic is None:
                    continue
                uw.sumo.trafficlight.setProgramLogic(ts_id, logic)

                program_id = self._original_program_ids.get(
                    ts_id, getattr(logic, "programID", None)
                )
                if program_id is not None:
                    uw.sumo.trafficlight.setProgram(ts_id, program_id)

        return obs, info
