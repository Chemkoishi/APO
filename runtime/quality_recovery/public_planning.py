def known_interval_legal(env, assembly_id, mapping, start, end):
    now = env.current_time
    checkpoints = {start, end} | {
        e.effective_at
        for e in env.engine.events
        if e.known_at <= now and e.occurred_at <= now and start <= e.effective_at <= end
    }
    checkpoints.update(at for at in env.engine.known_policy_boundaries(now) if start <= at <= end)
    return all(
        env.engine.check_combination(assembly_id, mapping, at, knowledge_time=now).allowed
        for at in checkpoints
    )
