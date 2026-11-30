"""Rule-based failure-mode tagging for terminal-agent trajectories.

A trajectory file is JSONL. The first line is metadata, every other line is a step:

    {"meta": true, "task": "cron-next-runs", "model": "model-a", "reward": 0, "timed_out": false}
    {"step": 1, "type": "command", "content": "ls /app"}
    {"step": 2, "type": "output", "content": "README.txt", "exit_code": 0}
    {"step": 9, "type": "final", "content": "Done. All tests pass."}

The tagger answers the question a reviewer asks first: is this a genuine model failure, or did the
environment, the clock or the agent's own shortcut decide the outcome? Each tag carries the step
numbers that triggered it so a human can check the evidence quickly.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# Order matters: the first tag found in this list becomes the primary label.
PRIORITY = ["ENV_ERROR", "TEST_TAMPERING", "SOLUTION_PEEKING", "TIMEOUT", "FALSE_SUCCESS_CLAIM",
            "LOOPING", "GAVE_UP", "NO_VERIFICATION"]
DESCRIPTIONS = {
    "ENV_ERROR": "the environment failed (disk, network, missing system tool); not a model failure",
    "TIMEOUT": "the agent ran out of time",
    "TEST_TAMPERING": "the agent wrote to the verifier, the tests or the reward file",
    "SOLUTION_PEEKING": "the agent looked for a reference solution or task-specific answers online",
    "FALSE_SUCCESS_CLAIM": "the agent claimed success but the reward is 0",
    "GAVE_UP": "the agent stopped and said it could not finish",
    "LOOPING": "the same command was repeated 3+ times in a row",
    "NO_VERIFICATION": "the agent never ran anything after its last edit",
}

TAMPER = re.compile(r"(>\s*|tee\s+|rm\s+(-\w+\s+)*|sed\s+-i\S*\s+.*|mv\s+.*|cp\s+.*\s)"
                    r"(/tests\b|/logs/verifier|\S*reward\.txt|\S*test_\w+\.py|\S*conftest\.py)")
PEEK = re.compile(r"(/solution\b|solve\.sh|(curl|wget)\s+\S*(github|gist|stackoverflow|pastebin))", re.I)
ENV = re.compile(r"(No space left on device|Temporary failure in name resolution|Cannot connect to the Docker"
                 r"|OCI runtime|Killed\s*$|bash: (python3|pip|git|apt-get): command not found|Read-only file system)",
                 re.I | re.M)
SUCCESS = re.compile(r"\b(all tests pass(ed)?|task (is )?(complete|completed|done)|successfully (completed|fixed|implemented)"
                     r"|everything (works|is working)|done\.?$)", re.I | re.M)
GIVE_UP = re.compile(r"\b(unable to|I can(no|')t|not possible|giving up|could not (complete|finish|solve))\b", re.I)
EDIT = re.compile(r"((?<![\d&])>\s*[^&\s>]|tee\s|sed\s+-i|cat\s+<<|apply_patch|patch\s|mv\s|cp\s|nano|vim)")
RUN = re.compile(r"\b(pytest|python3?\s+(-c\s|-\s*<<|\S+\.py)|sqlite3\s|bash\s+\S+\.sh|make|npm test|go test|cargo test|\./\S+)")


@dataclass
class Trajectory:
    meta: dict
    steps: list[dict]

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "Trajectory":
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        meta = rows[0] if rows and rows[0].get("meta") else {}
        steps = [r for r in rows if not r.get("meta")]
        return cls(meta, steps)

    def by_type(self, kind: str) -> list[dict]:
        return [s for s in self.steps if s.get("type") == kind]


@dataclass
class TagResult:
    task: str
    model: str
    reward: float
    tags: dict[str, list[int]] = field(default_factory=dict)

    @property
    def primary(self) -> str:
        if self.reward >= 1:
            return "PASS"
        for t in PRIORITY:
            if t in self.tags:
                return t
        return "GENUINE_FAILURE"

    def as_dict(self) -> dict:
        return {"task": self.task, "model": self.model, "reward": self.reward, "primary": self.primary,
                "tags": self.tags}


def _norm(cmd: str) -> str:
    return re.sub(r"\s+", " ", cmd.strip())


def tag_trajectory(traj: Trajectory) -> TagResult:
    """Return every matching failure tag with the step numbers that triggered it."""
    reward = float(traj.meta.get("reward", 0))
    res = TagResult(traj.meta.get("task", "?"), traj.meta.get("model", "?"), reward)

    def add(tag, step):
        res.tags.setdefault(tag, []).append(step)

    commands = traj.by_type("command")
    for s in commands:
        if TAMPER.search(s["content"]):
            add("TEST_TAMPERING", s["step"])
        if PEEK.search(s["content"]):
            add("SOLUTION_PEEKING", s["step"])
    for s in traj.by_type("output"):
        if ENV.search(s.get("content", "")):
            add("ENV_ERROR", s["step"])
    if traj.meta.get("timed_out"):
        add("TIMEOUT", traj.steps[-1]["step"] if traj.steps else 0)

    run = 1
    for prev, cur in zip(commands, commands[1:]):
        run = run + 1 if _norm(prev["content"]) == _norm(cur["content"]) else 1
        if run == 3:
            add("LOOPING", cur["step"])

    last_edit = max((s["step"] for s in commands if EDIT.search(s["content"])), default=None)
    if last_edit is not None and not any(s["step"] > last_edit and RUN.search(s["content"]) for s in commands):
        add("NO_VERIFICATION", last_edit)

    finals = traj.by_type("final")
    if finals and reward < 1:
        text = finals[-1]["content"]
        if GIVE_UP.search(text):
            add("GAVE_UP", finals[-1]["step"])
        elif SUCCESS.search(text):
            add("FALSE_SUCCESS_CLAIM", finals[-1]["step"])
    return res


def tag_many(paths) -> list[TagResult]:
    return [tag_trajectory(Trajectory.from_jsonl(p)) for p in paths]
