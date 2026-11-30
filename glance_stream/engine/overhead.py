"""Independent, session-local hybrid decoder ablations."""

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class DecodeFixes:
    state_slots: bool = True
    one_token: bool = True
    attention: bool = True

    @classmethod
    def arm(cls, name):
        names = [f.name for f in fields(cls)]
        if name not in ("item3", "all", *names):
            raise ValueError(f"unknown decoder arm {name}")
        return cls(**{fix: name in ("all", fix) for fix in names})
