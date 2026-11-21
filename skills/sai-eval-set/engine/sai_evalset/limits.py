"""Every number the engine holds to, which SKILL.md and the references quote (a test holds them to the same values)."""

MAX_JSON_MB = 512                # a .json export is read whole up to this size; JSON Lines is streamed
MAX_TRACES_DEFAULT = 5000        # mine stops after this many traces unless --max-traces says otherwise
MAX_TRACES_CAP = 100_000
USER_MAX_CHARS = 4000            # a user message kept in a candidate, masked, is cut here
ANSWER_MAX_CHARS = 4000          # and so is an answer
TOOL_ARGS_MAX_CHARS = 400        # and a tool call's arguments
MAX_VERBATIM_USER_CHARS = 400    # a user message longer than this is never used word for word (plan-settable)
PAGE_SIZE = 50                   # list prints this many candidates a page
SHOW_MAX = 4000                  # show cuts what it prints here
COLUMN_PREVIEW = 60              # import --columns previews a column's first value this long, masked
MAX_LABEL = 80                   # a set's label
LARGEST_CLUSTER_SHARE = 0.10     # check warns when one cluster holds more of the cases than this
