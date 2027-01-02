"""Skill lookup and the agent wrapper that attaches a skill to every request."""

from __future__ import annotations

from dataclasses import replace
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path


def find_skill_path(recipe_dir: Path, skill: str) -> Traversable:
    """Return ``skill``'s ``SKILL.md``: recipe-local override, else packaged."""
    if not skill or any(part in skill for part in ("/", "\\", "..")):
        raise ValueError(f"Invalid skill name: {skill!r}")
    for root in (recipe_dir, *recipe_dir.parents):
        path = root / ".agents" / "skills" / skill / "SKILL.md"
        if path.is_file():
            return path
    builtin = files("espnet3.bin.atlas.resources").joinpath("skills", skill, "SKILL.md")
    if builtin.is_file():
        return builtin
    raise FileNotFoundError(
        f"Skill '{skill}' not found under .agents/skills from {recipe_dir} "
        "or in packaged ATLAS skills"
    )


class SkillAgent:
    """Agent wrapper that attaches a skill's ``SKILL.md`` to every request."""

    def __init__(self, agent, skill_path: Traversable):
        """Wrap ``agent`` so each request carries ``skill_path``'s instructions."""
        self.agent = agent
        self.skill_path = skill_path

    def run(self, request, artifact_dir=None):
        """Inject the skill instructions and delegate to the wrapped agent."""
        context_files = dict(request.context_files)
        context_files["skill_instructions"] = self.skill_path.read_text(
            encoding="utf-8"
        )
        request = replace(request, context_files=context_files)
        return self.agent.run(request, artifact_dir=artifact_dir)
