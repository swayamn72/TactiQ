"""Local, pseudonymous playtest records for decision practice."""

import json
from dataclasses import asdict, dataclass, field
from uuid import uuid4

from review_scenario import RECORDED_CALLS


@dataclass(frozen=True)
class Response:
    scenario: str
    call_before: str
    reason_before: str
    call_after: str
    reason_after: str
    friction: str = ""

    def __post_init__(self) -> None:
        if not self.scenario or not self.reason_before.strip() or not self.reason_after.strip():
            raise ValueError("The scenario and both explanations are required.")
        if self.call_before not in RECORDED_CALLS or self.call_after not in RECORDED_CALLS:
            raise ValueError("Choose a valid call before and after the review.")


@dataclass
class PlaytestSession:
    seed: int
    rounds_per_call: int
    contact_rate: float
    holding_bonus: float
    session_id: str = field(default_factory=lambda: uuid4().hex)
    responses: dict[str, Response] = field(default_factory=dict)

    def add(self, response: Response) -> None:
        if response.scenario in self.responses:
            raise ValueError("This situation already has a saved response.")
        self.responses[response.scenario] = response

    def export(self) -> str:
        return json.dumps({
            "schema_version": 1,
            "data_source": "synthetic simulator",
            "session_id": self.session_id,
            "seed": self.seed,
            "rounds_per_call_and_assumption": self.rounds_per_call,
            "encounter": {"contact_rate": self.contact_rate, "holding_bonus": self.holding_bonus},
            "responses": [
                {**asdict(response), "changed_call": response.call_after != response.call_before}
                for response in self.responses.values()
            ],
        }, ensure_ascii=False, indent=2) + "\n"
