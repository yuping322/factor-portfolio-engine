"""Production monitoring metrics (implementation-plan.md W-O-7): pure
functions over a sequence of run manifest-shaped records, computing the
KPIs target-system.md section 11.4 names — solve success rate, audit
failure rate, replay failure rate, data freshness. No metrics backend
(Prometheus, StatsD, ...) is wired up; these functions produce plain
numbers a caller pushes to whatever backend the deployment uses."""
