"""Scheduler trigger contract (implementation-plan.md W-O-6): the shape a
production scheduler (cron, an event bus, a workflow engine) hands to a
Worker to produce one RunSpec. No scheduler daemon is included — this is
the contract a scheduler and a Worker agree on, and a pure function that
renders it into a concrete run_id/decision_at/known_at_cutoff triple."""
