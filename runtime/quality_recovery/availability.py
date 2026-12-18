"""Per-use availability of a physical component."""


def availability(env):
    rows = []
    for assembly in env.scenario.catalog.assemblies:
        for slot in assembly.slots:
            for part in env.scenario.catalog.parts:
                if part.item_id not in env.engine.use_rules[slot.use_rule_id].item_ids:
                    continue
                rows.append(
                    {
                        "part_id": part.part_id,
                        "version": part.version,
                        "batch_id": part.batch_id,
                        "assembly_id": assembly.assembly_id,
                        "slot_id": slot.slot_id,
                        "order_id": assembly.order_id,
                        "qualification": env.engine.qualify(
                            part.part_id, assembly.assembly_id, slot.slot_id, env.current_time
                        ).to_dict(),
                        "manufactured_and_arrived": env._part_present(part.part_id),
                        "quarantined": part.part_id in env.ledger.quarantined_parts,
                        "physically_locked": part.part_id in env.part_locks,
                        "bound_order": env.ledger.order_bindings.get(part.part_id),
                        "note": "Qualification is for this use. Allocation additionally requires a complete legal combination, physical availability and any scoped transfer approval.",
                    }
                )
    return {"at_time": env.current_time, "knowledge_time": env.current_time, "rows": rows}
