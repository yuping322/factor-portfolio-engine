"""Independent audit components: the actual publish gate.

Everything here re-parses raw input files or re-derives values from
already-published output — never from a Pack's own loaded, in-memory
objects. That is what "independent" means (see implementation-plan.md
W-X-4): a Pack's own DecisionModel.audit() is a fast internal self-check
that runs inside the same process as its solver and can share its bugs;
this package is the check that cannot.
"""
