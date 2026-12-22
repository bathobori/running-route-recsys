"""Direction-agnostic helpers shared by every script in src/.

Nothing in here knows which research direction it is serving. That is the point: the
directions must differ in what counts as an item and in nothing else, or their numbers
stop being comparable.

Not a numbered pipeline step. See ../items/__init__.py for the part that does vary.
"""
