"""A stand-in for NeMo Compass's trace_ingest, for the tests of the conversion helper that must not need the network.

It keeps the three behaviours the helper depends on: the ATIF loader reads one trajectory a line and rejects what Compass
rejects (no steps, no ATIF schema), a canonical trace can be copied with changes and dumped as one JSON line, and the filesystem
loader reads canonical lines back. FAKE_CRASH in the environment makes the ATIF loader raise ("raise", with a message that quotes
a task) or kill the process ("exit"); a trajectory that holds the text REJECT-ME is rejected.
"""
