"""Item definitions — the one thing a research direction is allowed to change.

A direction answers a single question: what counts as an item that two runners can be
said to share? Everything else — the split, the baselines, the metrics, the ceiling —
comes from common/protocol.py unchanged, because that is what makes the directions
comparable to each other.

Interface
  NAME              short slug, also the results/<NAME>/ folder
  items_of(frame)   long table with columns user_id, item, start_ts; one row per
                    interaction, so one row per workout for a whole-route item and many
                    rows per workout for a bag of cells or segments
  params()          the parameters that produced it, recorded in the result JSON

Each direction's module is added on that direction's own branch, next to the scripts that
exercise it, so main only ever carries an item definition some script actually runs.

  whole_route.py    main                 start cell + end cell + distance bucket
  cells.py          bag-of-coordinates   the unordered set of cells the trace crosses
  segments.py       segments             the OSM way segments the trace is matched onto
"""
