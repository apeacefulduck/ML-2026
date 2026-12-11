"""Short, direction-preserving boost for a valid autonomous start."""
class StartBoost:
    def __init__(self, duration_ms=200, start_pwm=90, base_pwm=60, max_pwm=155):
        self.duration = duration_ms / 1000.0
        self.start_pwm = start_pwm
        self.base_pwm = base_pwm
        self.max_pwm = max_pwm
        self.until = 0.0

    def apply(self, now, just_started, paused, valid, mode, left, right):
        if paused or not valid or mode != 'pwm':
            self.until = 0.0
            return left, right, False
        if just_started:
            self.until = now + self.duration
        if now >= self.until or self.base_pwm <= 0:
            return left, right, False
        factor = self.start_pwm / self.base_pwm
        # Scale both sides together so a stationary inner wheel stays stationary.
        peak = max(left, right)
        if peak > 0:
            factor = min(factor, self.max_pwm / peak)
        return int(round(left * factor)), int(round(right * factor)), True
