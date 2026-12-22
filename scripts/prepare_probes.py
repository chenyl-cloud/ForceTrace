"""Create a separate local copy with synthetic omissions and untrusted notes for v0.4."""

from forcetrace.prepare import build
from forcetrace.profiles import CURRENT
from forcetrace.trial import FIXTURE

if __name__ == "__main__":
    info = build(FIXTURE, fixture=True, profile=CURRENT)
    print("受控开发库就绪", info["model_version"])
