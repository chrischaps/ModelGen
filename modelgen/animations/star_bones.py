"""Bone roles shared by the star clips (``star_wave``, ``star_shrug``, ``star_point``).

The star is a second character riding inside starthing's head: a body bone
(optional — it lets the whole star lean and bob) and two arms, each an upper
bone and (optionally) a forearm from the elbow out, nothing else. Its clips key
*only* these bones, so they sit on an NLA layer above any body clip (idle / fly
/ walk) without touching it. Clips must cope with ``body``, ``right_fore`` and
``left_fore`` being ``None`` (a one-bone star arm on an older rig).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StarBones:
    """Which bone plays which role. ``None`` skips the role."""

    right: str | None = "star_arm.R"
    left: str | None = "star_arm.L"
    right_fore: str | None = "star_fore.R"
    left_fore: str | None = "star_fore.L"
    body: str | None = "star"

    def present(self, arm) -> "StarBones":
        names = {b.name for b in arm.data.bones}

        def keep(n):
            return n if n in names else None

        return StarBones(
            right=keep(self.right), left=keep(self.left),
            right_fore=keep(self.right_fore), left_fore=keep(self.left_fore),
            body=keep(self.body),
        )

    def all(self) -> list[str]:
        return [n for n in (self.body, self.right, self.left, self.right_fore, self.left_fore) if n]

    def arm(self, side: str) -> str | None:
        return self.right if side.upper() == "R" else self.left

    def fore(self, side: str) -> str | None:
        return self.right_fore if side.upper() == "R" else self.left_fore
