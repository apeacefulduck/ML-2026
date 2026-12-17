"""Short, direction-preserving boost for a valid autonomous start."""

LEGACY_START_BOOST = {
    "start_boost_pwm": 75,
    "start_boost_ms": 1000,
    "relaunch_boost": False,
}

DEFAULT_START_BOOST = {
    "start_boost_pwm": 105,
    "start_boost_ms": 250,
    "relaunch_boost": True,
}


class StartBoost:
    def __init__(self, duration_ms=250, start_pwm=105, base_pwm=62, max_pwm=210):
        self.duration_ms = duration_ms
        self.start_pwm = start_pwm
        self.base_pwm = base_pwm
        self.max_pwm = max_pwm
        self.until = 0.0

    @property
    def duration(self):
        return self.duration_ms / 1000.0

    @duration.setter
    def duration(self, value):
        self.duration_ms = value * 1000.0

    def cancel(self):
        self.until = 0.0

    def apply(self, now, just_started, paused, valid, mode, left, right):
        if (
            paused
            or not valid
            or mode != 'pwm'
            or (left == 0 and right == 0)
            or self.duration_ms <= 0
            or self.start_pwm <= 0
        ):
            self.until = 0.0
            return left, right, False
        if just_started:
            self.until = now + (self.duration_ms / 1000.0)
        if now >= self.until:
            return left, right, False
        peak = max(abs(left), abs(right))
        if peak <= 0 or peak >= self.start_pwm:
            return left, right, False
        # Scale both sides together so a stationary inner wheel stays stationary.
        factor = self.start_pwm / peak
        if self.max_pwm > 0:
            factor = min(factor, self.max_pwm / peak)
        return int(round(left * factor)), int(round(right * factor)), True
