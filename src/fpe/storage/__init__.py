"""Run Bundle publish target and run index (implementation-plan.md W-O-3/W-O-4).

Two separate things live here, deliberately kept apart:

1. The publish *spec* — what a Run Bundle contains, and the rule that
   ``manifest.json`` is the sole commit marker (kernel/artifacts.py's
   ``LocalRunStore``/``RunWriter``, using ``os.replace()`` for atomic
   staging-directory-to-final-directory publication). This is business
   logic: it does not change based on where the bytes end up.
2. *Where* the bytes end up — currently always a local, configured root
   folder (``publish_root`` in the RunSpec). There is no swappable
   backend Protocol here, on purpose: a Protocol whose only real,
   tested implementation is "the local filesystem" is not an
   abstraction, it is a speculative dependency. A real object-store
   backend (S3/MinIO — which has no atomic "rename a prefix", so it
   would need its own manifest-last commit strategy, not this one) gets
   built when there is a real bucket to build and test it against, not
   before. Until then, "where a run publishes" is a one-line config
   change (the root path), never a code change.

``run_index.py`` is the same split applied to run/release bookkeeping:
the approval state machine (``record_release()`` can only ever insert
``PENDING``; ``approve_release()`` is the only path to ``APPROVED`` — the
technical rendering of ADR-0001 section 6, "the optimizer never approves
its own output") is enforced at the API surface and does not depend on
which database sits behind it. SQLite today; a different DSN later is a
config change to the same three methods, not a redesign.
"""
