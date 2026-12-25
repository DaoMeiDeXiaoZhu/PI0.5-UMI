"""Cooperative per-target IK budget without changing the legacy motion worker.

Normal targets use exactly the original solver/seed. Difficult targets try a
shorter Cartesian step instead of 50 random restarts of an obsolete target.
No SDK calls, background solver threads, or mutation of legacy module globals.
"""
import time
import types

import numpy as np
from scipy.spatial.transform import Rotation


class SolveExpired(Exception):
    pass


class CheckedModel:
    def __init__(self, owner):
        self.owner = owner

    def __getattr__(self, name):
        return getattr(self.owner.model, name)

    def fkine(self, *args, **kwargs):
        self.owner.check()
        return self.owner.model.fkine(*args, **kwargs)

    def jacobian(self, *args, **kwargs):
        self.owner.check()
        return self.owner.model.jacobian(*args, **kwargs)


class BudgetedIK:
    def __init__(self, model, stopped, cfg):
        self.model, self.stopped = model, stopped
        self.budget = float(cfg.get('ik_budget_seconds', .028))
        self.primary_budget = float(cfg.get('ik_primary_seconds', .014))
        if not .005 <= self.primary_budget <= self.budget <= .033:
            raise ValueError('Human IK budgets must fit a 30Hz control period')
        self.proxy = CheckedModel(self)
        method = model.ikine
        # Keep numerical code unchanged. Capture the solver's branch warnings
        # as counters instead of synchronous print calls in the control thread.
        function = types.FunctionType(method.__func__.__code__,
            {**method.__func__.__globals__, 'print': self.warning},
            method.__func__.__name__, method.__func__.__defaults__, method.__func__.__closure__)
        self.solve = types.MethodType(function, self.proxy)
        self.failed_targets = 0
        self.started = None
        self.stats = {}

    def warning(self, *args, **kwargs):
        self.stats['branch_warnings'] += 1

    def begin(self, packet):
        if self.started is not None and not self.stats['solution_found']:
            self.failed_targets += 1
        self.started = time.monotonic()
        self.deadline = self.started + self.budget
        self.attempt_deadline = self.deadline
        self.seed = None
        self.stats = dict(attempts=0, timeouts=0, branch_warnings=0,
                          solution_found=False, fraction=0., seconds=0.,
                          failed_targets=self.failed_targets)
        packet['ik_diagnostics'] = self.stats

    def check(self):
        if self.stopped.is_set() or time.monotonic() >= self.attempt_deadline:
            raise SolveExpired()

    def ikine(self, desired, seed):
        # The legacy worker may call this another 50 times. Exhausted attempts
        # return immediately; only two numerical solves per target are allowed.
        if self.stopped.is_set() or self.stats['attempts'] >= 2 or time.monotonic() >= self.deadline:
            return None
        attempt = self.stats['attempts']
        self.stats['attempts'] += 1
        if self.seed is None:
            self.seed = np.asarray(seed).copy()
        fraction = (1., .5)[attempt]
        duration = self.primary_budget if attempt == 0 else self.budget - self.primary_budget
        self.attempt_deadline = min(self.deadline, time.monotonic() + duration)
        try:
            self.check()
            target = desired.copy()
            if fraction != 1.:
                current = self.proxy.fkine(self.seed, unit='degrees')
                target[:3, 3] = current[:3, 3] + fraction * (desired[:3, 3] - current[:3, 3])
                rotation = Rotation.from_matrix(current[:3, :3].T @ desired[:3, :3]).as_rotvec()
                target[:3, :3] = current[:3, :3] @ Rotation.from_rotvec(fraction * rotation).as_matrix()
            result = self.solve(target, self.seed.copy())
            self.check()
            if result is not None:
                result = np.asarray(result, dtype=float)
                lower, upper = self.model.joint_limits['lower'], self.model.joint_limits['upper']
                # Same 40 degree branch guard and URDF bounds as legacy worker.
                if (result.shape != self.seed.shape or not np.isfinite(result).all()
                        or np.any(np.abs(result - self.seed) > 40.)
                        or np.any(result < np.degrees(lower)) or np.any(result > np.degrees(upper))):
                    return None
                self.stats.update(solution_found=True, fraction=fraction)
            return result
        except SolveExpired:
            self.stats['timeouts'] += 1
            return None
        finally:
            self.stats['seconds'] = time.monotonic() - self.started
