"""Local ARC-AGI solving. No hosted model and no network at solve time.

Grid tasks are JSON files in the ARC-AGI-1 / ARC-AGI-2 format. The search is
a short program in a grid DSL, shortest first. A tiny ranker trained only on
programs that fit demonstration pairs can break ties. It starts at zero.

The optional ``arc-agi`` package (MIT) is the ARC-AGI-3 game toolkit. It is
not imported unless the caller asks. Solving a JSON task does not need it.
"""
