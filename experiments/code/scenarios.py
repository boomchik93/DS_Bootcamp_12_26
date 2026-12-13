from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    day: int
    stress: bool = False

    @property
    def column(self) -> str:
        return "stress" if self.stress else "score"

    @property
    def key(self) -> int:
        # Legacy cache files use suffix 5 for day 4 with reduced history.
        return 5 if self.stress else self.day


STRESS = Scenario(4, stress=True)
SCENARIOS = (Scenario(3), Scenario(4), STRESS)
