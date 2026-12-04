"""Local-model runners for the JMLE benchmark.

Backends produce next-token logprob distributions (and, for the Reasoned
condition, generations) for local models so that option probabilities can be
extracted with the shared Jev-compatible scoring protocol.

See docs/LOCAL_RUNNER_NOTES.md and protocol/MEDGEMMA2_EXTENSION.md.
"""
