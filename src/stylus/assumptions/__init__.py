"""Plain-text beliefs the user can edit.

A learned rewrite must not replace a file the user has touched. The edit is
strong supervision: it is stored with high training priority and the learned
proposal is refused.
"""
