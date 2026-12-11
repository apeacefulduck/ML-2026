"""Pause, pivot toward a visible target, resume when centered."""
class StopTurn:
    def __init__(self, entry=0.16, exit=0.07, wait_s=0.20, timeout_s=2.0, pivot_pwm=150, stable_frames=3):
        self.entry=entry; self.exit=exit; self.wait_s=wait_s; self.timeout_s=timeout_s
        self.pivot_pwm=pivot_pwm; self.stable_frames=stable_frames
        self.state='drive'; self.started=0.; self.stable=0

    def step(self, now, enabled, valid, x):
        if not enabled or not valid or x is None:
            self.state='drive'; self.stable=0
            return None, False
        error=x-0.5
        if self.state=='drive' and abs(error)>=self.entry:
            self.state='wait'; self.started=now; self.stable=0
        if self.state=='wait':
            if now-self.started<self.wait_s: return 'X',False
            self.state='turn'
        if self.state=='turn':
            if now-self.started>=self.wait_s+self.timeout_s:
                self.state='drive'; return 'X',True
            if abs(error)<=self.exit:
                self.stable+=1
                if self.stable>=self.stable_frames:
                    self.state='drive'; self.stable=0; return None,False
                return 'X',False
            self.stable=0
            return (f'M,{-self.pivot_pwm},{self.pivot_pwm}' if error<0 else f'M,{self.pivot_pwm},{-self.pivot_pwm}'),False
        return None,False
