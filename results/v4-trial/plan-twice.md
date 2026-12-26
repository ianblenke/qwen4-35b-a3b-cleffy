# Arm A reading each request twice (written 2026-12-25 16:10 EST, before the run; user OK'd about 10 units)
- Same weights as arm A (known answers), same questions; the backbone reads the request twice, the head uses the second reading. A read once is already scored.
- Main measure: A twice minus A once, index benchmarks and held-out sources each counted equally, 95% interval from resampling requests (breakdown.py).
- Pass: interval above 0 and at least +1.0 point, and procedural not down by more than 1 point. Then v4 trains on doubled requests. Cost to weigh: about twice the reading time.
- Check first: AG News read once on this runtime must repeat arm A's saved answers.
- About 50 minutes of card, 10 units; hard stop 1.25 h = 15.4 units.
