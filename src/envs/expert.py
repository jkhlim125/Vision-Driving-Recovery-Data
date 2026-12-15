"""Privileged PD expert: sees own CTE (the camera models never do).

steer = +(KP * cte + KD * dcte) on our own CTE (sign opposite to sim cte), throttle fixed.
Gains from stage 0 (docs/run-log.md 2026-12-11): |CTE| mean 0.27 over a lap, recovers from the whole protocol grid.
"""
KP, KD, THROTTLE = 1.0, 5.0, 0.2


class PDExpert:
    def __init__(self, kp: float = KP, kd: float = KD, throttle: float = THROTTLE):
        self.kp, self.kd, self.throttle = kp, kd, throttle
        self.prev = None

    def reset(self):
        self.prev = None

    def steer(self, cte: float) -> float:
        d = 0.0 if self.prev is None else cte - self.prev
        self.prev = cte
        return max(-1.0, min(1.0, self.kp * cte + self.kd * d))
