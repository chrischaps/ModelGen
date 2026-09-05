"""Per-character profiles.

The rig, the clips and the animation toolkit are generic: they know bone *roles*
and nothing about any one model. Everything a specific character needs on top —
extra bones, how its geometry is measured, pose corrections for its odd
proportions — lives here, so the generic modules never grow character cases.
"""
