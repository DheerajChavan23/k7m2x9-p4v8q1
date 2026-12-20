"""Skill discovery, YAML frontmatter parsing, and trigger matching."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class SkillDefinition:
    """Parsed Skill metadata and markdown instructions.

    Responsibilities:
        - Store skill name, description, trigger keywords, and prompt body.
    """

    name: str
    description: str
    triggers: list[str]
    instructions: str


class SkillLoader:
    """Discovers and matches Markdown Skill playbooks under `skills/*.md`.

    Responsibilities:
        - Parse YAML frontmatter and markdown instructions from disk.
        - Match incoming user messages against registered trigger phrases.
    """

    def __init__(self, skills_dir: str | Path = "skills") -> None:
        """Load all `*.md` skill files from `skills_dir`.

        Args:
            skills_dir: Root directory containing markdown skill files.
        """
        self.skills_dir = Path(skills_dir)
        self.skills: list[SkillDefinition] = self._load_skills()

    def _load_skills(self) -> list[SkillDefinition]:
        """Scan `skills_dir` for `*.md` files and parse them."""
        if not self.skills_dir.exists():
            return []

        loaded: list[SkillDefinition] = []
        for skill_file in sorted(self.skills_dir.glob("*.md")):
            parsed = self._parse_skill_file(skill_file)
            if parsed is not None:
                loaded.append(parsed)
        return loaded

    @staticmethod
    def _parse_skill_file(path: Path) -> SkillDefinition | None:
        """Parse YAML frontmatter and markdown instructions from a skill `.md` file.

        Args:
            path: Path to a markdown skill file.

        Returns:
            `SkillDefinition` if valid frontmatter is found, otherwise None.
        """
        raw = path.read_text(encoding="utf-8")
        if not raw.startswith("---"):
            return None

        parts = raw.split("---", 2)
        if len(parts) < 3:
            return None

        frontmatter = yaml.safe_load(parts[1]) or {}
        body = parts[2].strip()
        name = str(frontmatter.get("name") or path.stem).strip()
        description = str(frontmatter.get("description") or "").strip()
        triggers = [str(t).strip().lower() for t in (frontmatter.get("triggers") or []) if t]

        return SkillDefinition(
            name=name,
            description=description,
            triggers=triggers,
            instructions=body,
        )

    def match_skill(self, user_message: str) -> SkillDefinition | None:
        """Return the first Skill whose trigger phrase matches `user_message`.

        Args:
            user_message: Raw user query string.

        Returns:
            Matching `SkillDefinition` or None if no trigger applies.
        """
        text = user_message.lower()
        for skill in self.skills:
            for trigger in skill.triggers:
                pattern = rf"\b{re.escape(trigger)}\b"
                if re.search(pattern, text):
                    return skill
        return None
