"""Event-driven joint dispatch with immutable quality facts and physical locks."""

from __future__ import annotations

from dataclasses import dataclass, replace
import heapq
import itertools
import math

from .engine import EligibilityEngine
from .ledger import AllocationError, AllocationLedger
from .schema import EventKind
from .scheduling_schema import DispatchAction, RecoveryScenario, Task, TaskKind


@dataclass
class TaskState:
    status: str = "pending"
    remaining: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    segment_start: float | None = None
    resources: tuple[str, ...] = ()
    assignments: tuple[tuple[str, str], ...] = ()
    locked_parts: tuple[str, ...] = ()
    generation: int = 0
    route_revision_id: str | None = None


class RecoveryEnv:
    def __init__(
        self,
        scenario: RecoveryScenario,
        *,
        planner_actor="synthetic-planner",
        shop_actor="synthetic-shop",
        combination_limit=10000,
    ):
        scenario.validate()
        self.scenario = scenario
        self.planner_actor, self.shop_actor = planner_actor, shop_actor
        self.combination_limit = combination_limit
        self.tasks = {t.task_id: t for t in scenario.tasks}
        self.resources = {r.resource_id: r for r in scenario.resources}
        self.producers = dict(scenario.part_producers)
        from .route_revisions import outcomes_by_version

        self.outcomes = outcomes_by_version(scenario.outcomes)
        self.engine = EligibilityEngine(scenario.catalog, scenario.initial_events)
        self.ledger = AllocationLedger(self.engine)
        if scenario.initial_assignments:
            frozen = set(scenario.initial_frozen_assemblies)
            # Preserve atomicity within each group; all allocations are checked
            # for physical uniqueness by the same ledger.
            for value in (False, True):
                group = {a: dict(m) for a, m in scenario.initial_assignments if (a in frozen) == value}
                if group:
                    self.ledger.allocate(group, actor_id=planner_actor, at_time=0, frozen=value)
        for event in scenario.external_events:
            self.engine.append(event)
        self.current_time = 0.0
        self.state = {t.task_id: TaskState(remaining=t.duration) for t in scenario.tasks}
        self.busy: dict[str, str] = {}
        self.part_locks: dict[str, str] = {}
        self.queue: list[tuple] = []
        self._sequence = 0
        self.segments: list[dict] = []
        self.log: list[dict] = []
        self.order_completion: dict[str, float] = {}
        self.order_first_completion: dict[str, float] = {}
        self.plan_changes = 0
        self.done = False
        self.terminal_reason: str | None = None
        self._impact_snapshots = {}
        self._sync_work_evidence()
        for event in (*scenario.initial_events, *scenario.external_events):
            self._schedule_fact(event)
        self._schedule_estimates(-1.0)
        self._schedule_routes(-1.0)
        for kind, identity, rule in self.engine.controlled_rules():
            activation = max(rule.known_at, rule.effective_at)
            if activation > 0:
                self._queue(activation, 0, "policy_boundary", (kind, identity))
                if 0 < rule.known_at < activation:
                    self._queue(rule.known_at, 2, "wake", "known-policy:" + kind + ":" + identity)
            if getattr(rule, "valid_until", None) is not None and rule.valid_until > 0:
                self._queue(rule.valid_until, 0, "policy_boundary", (kind, identity))
        self._queue(scenario.observation_end, 2, "wake", "public-observation-end")
        for task in scenario.tasks:
            self._queue(task.release_time, 2, "wake", task.task_id)
        for part in scenario.catalog.parts:
            self._queue(part.available_from, 2, "wake", part.part_id)
        for resource in scenario.resources:
            for left, right in resource.windows:
                self._queue(left, 2, "wake", resource.resource_id)
                if math.isfinite(right):
                    self._queue(right, 2, "wake", resource.resource_id)
        self._settle()

    def _queue(self, time, priority, kind, payload):
        self._sequence += 1
        heapq.heappush(self.queue, (float(time), priority, self._sequence, kind, payload))

    def _sync_work_evidence(self):
        from .route_revisions import tasks_at

        finished = {tid: row.finished_at for tid, row in self.state.items() if row.status == "finished"}
        self.tasks = tasks_at(self.scenario, self.current_time, finished)
        self.engine.bind_work(self.tasks, finished)

    def _schedule_routes(self, after):
        from .route_revisions import activation

        for row in self.scenario.route_revisions:
            if activation(row) > after:
                self._queue(activation(row), 0, "route_revision", row.revision_id)
            if after < row.known_at < activation(row):
                self._queue(row.known_at, 2, "wake", "known-route:" + row.revision_id)

    def _schedule_estimates(self, after):
        from .work_estimates import activation

        for estimate in self.scenario.work_estimates:
            if activation(estimate) > after:
                self._queue(activation(estimate), 0, "work_estimate", estimate.estimate_id)
            if after < estimate.known_at < activation(estimate):
                self._queue(estimate.known_at, 2, "wake", "known-estimate:" + estimate.estimate_id)

    def _apply_estimate(self, task_id):
        from .work_estimates import activation, live_segments, remaining, selected

        runtime = self.state[task_id]
        row = selected(self.scenario, task_id, self.current_time)
        if runtime.status == "finished" or row is None or activation(row) != self.current_time:
            return
        elapsed = self.current_time - runtime.segment_start if runtime.segment_start is not None else 0.0
        before = max(0.0, runtime.remaining - elapsed)
        after = remaining(self.scenario, task_id, self.current_time, live_segments(self))
        runtime.remaining = after + elapsed
        if runtime.status == "processing":
            runtime.generation += 1
            self._queue(self.current_time + after, 1, "complete", (task_id, runtime.generation))
        self.log.append(
            {
                "at_time": self.current_time,
                "action": "work_estimate_applied",
                "task_id": task_id,
                "estimate_id": row.estimate_id,
                "previous_remaining": before,
                "remaining": after,
            }
        )

    def _schedule_fact(self, event):
        activation = max(event.occurred_at, event.effective_at, event.known_at)
        self._queue(activation, 0, "quality", event.event_id)
        # An announcement may be actionable before effectivity. Waking here
        # does not make it effective, and no wake occurs before it is known.
        if event.known_at < activation:
            self._queue(event.known_at, 2, "wake", "known:" + event.event_id)
        if (
            event.kind is EventKind.TRANSFER_APPROVED
            and event.valid_until is not None
            and activation < event.valid_until
        ):
            self._queue(event.valid_until, 0, "approval_expired", event.event_id)

    def clone(self):
        other = object.__new__(RecoveryEnv)
        for name in (
            "scenario",
            "planner_actor",
            "shop_actor",
            "combination_limit",
            "tasks",
            "resources",
            "producers",
            "outcomes",
        ):
            setattr(other, name, getattr(self, name))
        other.engine = EligibilityEngine(self.scenario.catalog, self.engine.events)
        other.ledger = self.ledger.clone(other.engine)
        other.current_time = self.current_time
        other.state = {key: replace(value) for key, value in self.state.items()}
        other._sync_work_evidence()
        other.busy, other.part_locks = dict(self.busy), dict(self.part_locks)
        other.queue = list(self.queue)
        other._sequence = self._sequence
        other.segments, other.log = [dict(s) for s in self.segments], [dict(s) for s in self.log]
        other.order_completion = dict(self.order_completion)
        other.order_first_completion = dict(self.order_first_completion)
        other.plan_changes, other.done = self.plan_changes, self.done
        other.terminal_reason = self.terminal_reason
        other._impact_snapshots = dict(self._impact_snapshots)
        return other

    def _part_present(self, part_id):
        return self.engine.parts[part_id].available_from <= self.current_time and (
            part_id not in self.producers or self.state[self.producers[part_id]].status == "finished"
        )

    def _contexts(self, part_id, task=None):
        part = self.engine.parts[part_id]
        return [
            (assembly, slot)
            for assembly in self.scenario.catalog.assemblies
            if (task is None or task.assembly_id is None or assembly.assembly_id == task.assembly_id)
            and (task is None or task.order_id is None or assembly.order_id == task.order_id)
            for slot in assembly.slots
            if part.item_id in self.engine.use_rules[slot.use_rule_id].item_ids
        ]

    def _targets(self, event, part_id, task):
        part = self.engine.parts[part_id]
        if not self.engine.physically_matches(event.scope, part):
            return False
        contexts = self._contexts(part_id, task)
        if contexts:
            return any(
                event.scope.matches(part, a, s, self.engine.orders[a.order_id]) for a, s in contexts
            )
        scope = event.scope
        return (
            not (
                scope.order_ids or scope.assembly_ids or scope.requirement_ids or scope.configuration_ids
            )
            and (not scope.part_ids or part_id in scope.part_ids)
            and (not scope.batch_ids or part.batch_id in scope.batch_ids)
        )

    def _gate(self, task: Task) -> bool:
        if task.release_time > self.current_time:
            return False
        if any(self.state[p].status != "finished" for p in task.predecessors):
            return False
        from .evidence import required_results, task_evidence_ready

        if not task_evidence_ready(self, task):
            return False
        if not all(row["allowed"] for row in required_results(self.engine, task, self.current_time)):
            return False
        for need in task.quality_needs:
            if (
                not self._part_present(need.part_id)
                or not self.engine.qualify(
                    need.part_id, need.assembly_id, need.slot_id, self.current_time
                ).allowed
            ):
                return False
        facts = self.engine.snapshot(self.current_time)
        if task.authorization_event_id:
            approval = next((e for e in facts if e.event_id == task.authorization_event_id), None)
            if approval is None:
                return False
            if task.kind is TaskKind.QUALITY_REVIEW:
                if (
                    approval.kind is not EventKind.HOLD
                    or not self._targets(approval, task.part_id, task)
                    or any(
                        e.kind is EventKind.RESTORE and e.related_event_id == approval.event_id
                        for e in facts
                    )
                ):
                    return False
            if task.kind in {TaskKind.REWORK, TaskKind.INSPECTION}:
                rework = (
                    approval.kind is EventKind.REWORK_APPROVED
                    and task.part_id
                    and self._targets(approval, task.part_id, task)
                )
                replacement = (
                    task.kind is TaskKind.INSPECTION
                    and approval.kind is EventKind.REPLACEMENT_APPROVED
                    and task.assembly_id in approval.scope.assembly_ids
                    and task.part_id == approval.replacement_part_id
                )
                if not (rework or replacement):
                    return False
                if (
                    task.kind is TaskKind.REWORK and task.operation_id not in approval.approved_route
                ) or (
                    task.kind is TaskKind.INSPECTION
                    and task.inspection_id not in approval.required_inspections
                ):
                    return False
        if (
            task.part_id
            and task.kind in {TaskKind.REWORK, TaskKind.INSPECTION, TaskKind.QUALITY_REVIEW}
            and not self._part_present(task.part_id)
        ):
            return False
        if task.part_id and task.kind is TaskKind.PRODUCTION:
            restored = {
                e.related_event_id
                for e in facts
                if e.kind is EventKind.RESTORE and self._targets(e, task.part_id, task)
            }
            holds = [
                e
                for e in facts
                if e.kind is EventKind.HOLD
                and e.event_id not in restored
                and (task.order_id is not None or not (e.scope.order_ids or e.scope.assembly_ids))
                and self._targets(e, task.part_id, task)
            ]
            if holds:
                return False
        if task.kind is TaskKind.REPLACEMENT:
            if not self._part_present(task.replacement_part_id):
                return False
            try:
                self.ledger.clone().replace_installed(
                    task.assembly_id,
                    task.slot_id,
                    task.replacement_part_id,
                    permit_event_id=task.authorization_event_id,
                    actor_id=self.shop_actor,
                    at_time=self.current_time,
                )
            except (AllocationError, KeyError):
                return False
        elif task.kind is TaskKind.RESTORATION:
            try:
                self.ledger.clone().confirm_restoration(
                    task.assembly_id, actor_id=self.shop_actor, at_time=self.current_time
                )
            except (AllocationError, KeyError):
                return False
        elif task.kind is TaskKind.STOCK_RETURN:
            try:
                self.ledger.clone().return_removed_part(
                    task.part_id,
                    return_event_id=task.authorization_event_id,
                    assembly_id=task.assembly_id,
                    slot_id=task.slot_id,
                    actor_id=self.shop_actor,
                    at_time=self.current_time,
                )
            except (AllocationError, KeyError):
                return False
        elif (
            task.assembly_id and task.kind is not TaskKind.ASSEMBLY and task.kind is not TaskKind.REWORK
        ):
            allocation = self.ledger.allocations.get(task.assembly_id)
            paused_inspection = (
                task.kind is TaskKind.INSPECTION
                and task.authorization_event_id is not None
                and any(
                    self.state[t.task_id].status == "paused" and t.assembly_id == task.assembly_id
                    for t in self.scenario.tasks
                )
            )
            if allocation is None or (
                allocation.state not in {"installed", "awaiting_release"} and not paused_inspection
            ):
                return False
            if (
                task.kind is not TaskKind.INSPECTION
                and not self.ledger.readiness(task.assembly_id, self.current_time).allowed
            ):
                return False
        return True

    def _parts_for(self, task, assignments):
        parts = {need.part_id for need in task.quality_needs}
        if task.part_id:
            parts.add(task.part_id)
        if task.replacement_part_id:
            parts.add(task.replacement_part_id)
        if task.assembly_id:
            parts.update(p for _, p in assignments)
            if task.assembly_id in self.ledger.allocations:
                parts.update(p for _, p in self.ledger.allocations[task.assembly_id].assignments)
        return tuple(
            sorted(
                {
                    physical
                    for root in parts
                    for physical in self.engine.physical_units(root, self.current_time)
                }
            )
        )

    def _combinations(self, task):
        runtime = self.state[task.task_id]
        previous = self.ledger.allocations.get(task.assembly_id)
        if previous and previous.frozen:
            candidates = [previous.mapping()]
        elif runtime.assignments:
            candidates = [dict(runtime.assignments)]
        else:
            assembly = self.engine.assemblies[task.assembly_id]
            policy = self.engine.combination_rules.get(assembly.combination_rule_id)
            pool = [
                tuple(
                    p.part_id
                    for p in self.scenario.catalog.parts
                    if p.item_id in self.engine.use_rules[slot.use_rule_id].item_ids
                    and self._part_present(p.part_id)
                    and p.part_id not in self.ledger.quarantined_parts
                    and self.engine.qualify(
                        p.part_id, task.assembly_id, slot.slot_id, self.current_time
                    ).allowed
                )
                for slot in assembly.slots
            ]
            explicit = None if policy is None else policy.part_combinations
            rows = (
                [row for row in sorted(explicit) if all(part in pool[i] for i, part in enumerate(row))]
                if explicit is not None
                else None
            )
            count = len(rows) if rows is not None else math.prod(len(row) for row in pool)
            if count > self.combination_limit:
                raise RuntimeError(
                    "Candidate combination limit exceeded; configure an explicit approximate candidate policy."
                )
            candidates = [
                dict(zip((s.slot_id for s in assembly.slots), row))
                for row in (rows if rows is not None else itertools.product(*pool))
            ]
        for mapping in candidates:
            if not all(self._part_present(p) for p in mapping.values()):
                continue
            if not self.engine.check_combination(task.assembly_id, mapping, self.current_time).allowed:
                continue
            if previous and previous.frozen:
                yield tuple(sorted(mapping.items())), ()
                continue
            owners = {
                p: a.assembly_id for a in self.ledger.allocations.values() for _, p in a.assignments
            }
            releases = tuple(
                sorted(
                    {
                        owners[p]
                        for p in mapping.values()
                        if p in owners and owners[p] != task.assembly_id
                    }
                )
            )
            try:
                self.ledger.clone().allocate(
                    {task.assembly_id: mapping},
                    actor_id=self.planner_actor,
                    at_time=self.current_time,
                    frozen=True,
                    release_reservations=releases,
                )
            except AllocationError:
                continue
            yield tuple(sorted(mapping.items())), releases

    def dispatch_actions(self) -> tuple[DispatchAction, ...]:
        if self.done:
            return ()
        result = []
        for task in self.tasks.values():
            runtime = self.state[task.task_id]
            if runtime.status not in {"pending", "paused"} or not self._gate(task):
                continue
            options = (
                self._combinations(task)
                if task.kind is TaskKind.ASSEMBLY
                else [(runtime.assignments, ())]
            )
            for mapping, releases in options:
                parts = self._parts_for(task, mapping)
                if any(not self._can_access(task, p) for p in parts):
                    continue
                for bundle in task.resource_options:
                    if any(
                        r in self.busy
                        or not self.resources[r].covers(
                            self.current_time, self.current_time + runtime.remaining
                        )
                        for r in bundle
                    ):
                        continue
                    result.append(DispatchAction(task.task_id, bundle, mapping, releases))
        return tuple(result)

    def _can_access(self, task, part_id):
        # No dismantling/access instruction is represented yet. Recovery of a
        # source assembly already enclosed by another physical assembly cannot
        # assume that source-only permission also grants access through its parent.
        if (
            task.assembly_id
            and task.authorization_event_id
            and task.kind in {TaskKind.REWORK, TaskKind.REPLACEMENT, TaskKind.INSPECTION}
        ):
            outputs = {
                row.part_id
                for row in self.scenario.catalog.assembly_outputs
                if row.assembly_id == task.assembly_id
            }
            for aid, allocation in self.ledger.allocations.items():
                if aid != task.assembly_id and (allocation.frozen or allocation.state != "reserved"):
                    if any(
                        outputs & self.engine.physical_units(root, self.current_time)
                        for _, root in allocation.assignments
                    ):
                        return False
        owners = {
            tid
            for tid, runtime in self.state.items()
            if runtime.status in {"processing", "paused"} and part_id in runtime.locked_parts
        }
        if part_id in self.part_locks:
            owners.add(self.part_locks[part_id])
        # An explicitly authorized in-place recovery task may work on a paused
        # assembly. Its frozen material allocation remains intact throughout.
        return all(
            owner == task.task_id
            or (
                self.state[owner].status == "paused"
                and task.authorization_event_id is not None
                and task.kind in {TaskKind.REWORK, TaskKind.INSPECTION}
                and task.assembly_id is not None
                and self.tasks[owner].assembly_id == task.assembly_id
            )
            for owner in owners
        )

    def _refresh_part_lock(self, part_id):
        owners = [
            tid
            for tid, runtime in self.state.items()
            if runtime.status in {"processing", "paused"} and part_id in runtime.locked_parts
        ]
        if not owners:
            self.part_locks.pop(part_id, None)
            return
        self.part_locks[part_id] = min(
            owners,
            key=lambda tid: (
                self.state[tid].status != "processing",
                self.tasks[tid].kind is not TaskKind.ASSEMBLY,
                tid,
            ),
        )

    def actions(self) -> tuple[DispatchAction, ...]:
        if self.done:
            return ()
        # WAIT availability does not disclose whether an unannounced quality
        # event exists in the simulator's future event stream.
        return (*self.dispatch_actions(), DispatchAction.wait())

    def step(self, action: DispatchAction):
        if self.done or action not in self.actions():
            raise ValueError("Action is not currently legal.")
        if action.is_wait:
            available_work = bool(self.dispatch_actions())
            target = (
                min(self.current_time + 1.0, self.scenario.horizon)
                if available_work
                else self.scenario.horizon
            )
            if self.queue:
                target = min(target, max(self.current_time, self.queue[0][0]))
            if target <= self.current_time:
                self._settle()
            else:
                self.current_time = target
                self._settle()
            return
        task = self.tasks[action.task_id]
        runtime = self.state[action.task_id]
        if task.kind is TaskKind.ASSEMBLY:
            previous = self.ledger.allocations.get(task.assembly_id)
            if previous is None or not previous.frozen:
                old = self.ledger.assignments_at(self.current_time)
                self.ledger.allocate(
                    {task.assembly_id: dict(action.assignments)},
                    actor_id=self.planner_actor,
                    at_time=self.current_time,
                    frozen=True,
                    release_reservations=action.release_reservations,
                )
                self.plan_changes += sum(
                    a in old and old.get(a) != self.ledger.assignments_at(self.current_time).get(a)
                    for a in ({task.assembly_id} | set(action.release_reservations))
                )
        runtime.status = "processing"
        runtime.route_revision_id = task.route_revision_id
        runtime.started_at = self.current_time if runtime.started_at is None else runtime.started_at
        runtime.segment_start = self.current_time
        runtime.resources, runtime.assignments = action.resources, action.assignments
        runtime.locked_parts = self._parts_for(task, action.assignments)
        runtime.generation += 1
        for resource in action.resources:
            self.busy[resource] = task.task_id
        for part in runtime.locked_parts:
            self.part_locks[part] = task.task_id
        self._queue(
            self.current_time + runtime.remaining, 1, "complete", (task.task_id, runtime.generation)
        )
        self.log.append(
            {
                "at_time": self.current_time,
                "action": "dispatch",
                "task_id": task.task_id,
                "resources": list(action.resources),
                "assignments": dict(action.assignments),
                "released_reservations": list(action.release_reservations),
            }
        )
        self._settle()

    def _close_segment(self, task_id, end_reason):
        runtime = self.state[task_id]
        elapsed = self.current_time - runtime.segment_start
        runtime.remaining = max(0.0, runtime.remaining - elapsed)
        self.segments.append(
            {
                "task_id": task_id,
                "kind": self.tasks[task_id].kind.value,
                "start": runtime.segment_start,
                "end": self.current_time,
                "resources": list(runtime.resources),
                "part_ids": list(runtime.locked_parts),
                "assignments": dict(runtime.assignments),
                "end_reason": end_reason,
                **(
                    {"route_revision_id": runtime.route_revision_id}
                    if runtime.route_revision_id is not None
                    else {}
                ),
            }
        )
        for resource in runtime.resources:
            if self.busy.get(resource) == task_id:
                del self.busy[resource]
        runtime.segment_start = None
        runtime.resources = ()

    def _processing_legal(self, task_id):
        task, runtime = self.tasks[task_id], self.state[task_id]
        if runtime.route_revision_id != task.route_revision_id:
            return False
        if not self._gate(task):
            return False
        if task.kind is TaskKind.ASSEMBLY:
            return self.engine.check_combination(
                task.assembly_id, dict(runtime.assignments), self.current_time
            ).allowed
        return True

    def _settle(self):
        while self.queue and self.queue[0][0] <= self.current_time:
            timestamp, _, _, kind, payload = heapq.heappop(self.queue)
            if kind in {
                "quality",
                "approval_expired",
                "policy_boundary",
                "work_estimate",
                "route_revision",
            }:
                from .impact import capture

                batch = [(kind, payload)]
                while (
                    self.queue
                    and self.queue[0][0] == timestamp
                    and self.queue[0][1] == 0
                    and self.queue[0][3]
                    in {
                        "quality",
                        "approval_expired",
                        "policy_boundary",
                        "work_estimate",
                        "route_revision",
                    }
                ):
                    _, _, _, next_kind, next_payload = heapq.heappop(self.queue)
                    batch.append((next_kind, next_payload))
                boundary = capture(self)
                self._sync_work_evidence()
                quality_ids = [identity for category, identity in batch if category == "quality"]
                policy_ids = [
                    identity[1] for category, identity in batch if category == "policy_boundary"
                ]
                estimate_ids = {identity for category, identity in batch if category == "work_estimate"}
                for task_id in sorted(
                    {
                        row.task_id
                        for row in self.scenario.work_estimates
                        if row.estimate_id in estimate_ids
                    }
                ):
                    self._apply_estimate(task_id)
                policy_ids += sorted(estimate_ids)
                route_ids = sorted(
                    identity for category, identity in batch if category == "route_revision"
                )
                policy_ids += route_ids
                for category, identity in batch:
                    if category == "work_estimate":
                        continue
                    if category == "route_revision":
                        self.log.append(
                            {
                                "at_time": self.current_time,
                                "action": "controlled_policy_boundary",
                                "policy_kind": "task_route",
                                "policy_id": identity,
                            }
                        )
                        continue
                    if category == "policy_boundary":
                        self.log.append(
                            {
                                "at_time": self.current_time,
                                "action": "controlled_policy_boundary",
                                "policy_kind": identity[0],
                                "policy_id": identity[1],
                            }
                        )
                        continue
                    transition = "effective" if category == "quality" else "expired"
                    self._impact_snapshots[identity, transition] = boundary
                    self.log.append(
                        {
                            "at_time": self.current_time,
                            "action": "quality_fact_effective"
                            if category == "quality"
                            else "transfer_approval_expired",
                            "event_id": identity,
                        }
                    )
                for task_id in list(self.state):
                    runtime = self.state[task_id]
                    if runtime.status == "processing" and not self._processing_legal(task_id):
                        from .impact import pause_triggers

                        if policy_ids:
                            from .impact import _restore

                            marginal = [
                                identity
                                for identity in quality_ids
                                if _restore(self, boundary, excluded={identity})._processing_legal(
                                    task_id
                                )
                            ]
                        else:
                            marginal = pause_triggers(self, boundary, task_id, quality_ids)
                        self._close_segment(task_id, "quality_pause")
                        runtime.status = "paused"
                        runtime.generation += 1
                        self.log.append(
                            {
                                "at_time": self.current_time,
                                "action": "pause",
                                "task_id": task_id,
                                "trigger_event_id": marginal[0] if len(marginal) == 1 else None,
                                "trigger_event_ids": quality_ids,
                                "marginal_trigger_event_ids": marginal,
                                **({"trigger_policy_ids": policy_ids} if policy_ids else {}),
                            }
                        )
            elif kind == "complete":
                task_id, generation = payload
                runtime = self.state[task_id]
                if runtime.status != "processing" or runtime.generation != generation:
                    continue
                task = self.tasks[task_id]
                outcome = self.outcomes.get((task_id, runtime.route_revision_id))
                emitted = (
                    ()
                    if outcome is None
                    else tuple(
                        replace(
                            e,
                            occurred_at=self.current_time,
                            known_at=self.current_time + outcome.known_delay,
                            effective_at=self.current_time + outcome.effective_delay,
                            work_completed_at=self.current_time
                            if e.work_completed_at is not None
                            or self.scenario.catalog.evidence_mode == "controlled"
                            and e.kind
                            in {
                                EventKind.REWORK_COMPLETED,
                                EventKind.INSPECTION_PASSED,
                                EventKind.RELEASE,
                                EventKind.ASSEMBLY_RELEASE,
                                EventKind.FINAL_ACCEPTANCE,
                                EventKind.RETURN_TO_STOCK,
                            }
                            else None,
                            work_task_id=task_id
                            if self.scenario.catalog.evidence_mode == "controlled"
                            and e.kind
                            in {
                                EventKind.REWORK_COMPLETED,
                                EventKind.INSPECTION_PASSED,
                                EventKind.RELEASE,
                                EventKind.ASSEMBLY_RELEASE,
                                EventKind.FINAL_ACCEPTANCE,
                                EventKind.RETURN_TO_STOCK,
                            }
                            else e.work_task_id,
                        )
                        for e in outcome.events
                    )
                )
                probe = EligibilityEngine(self.scenario.catalog, self.engine.events)
                for event in emitted:
                    probe.append(event)
                if task.kind is TaskKind.ASSEMBLY:
                    self.ledger.install(
                        task.assembly_id, actor_id=self.shop_actor, at_time=self.current_time
                    )
                elif task.kind is TaskKind.REPLACEMENT:
                    self.ledger.replace_installed(
                        task.assembly_id,
                        task.slot_id,
                        task.replacement_part_id,
                        permit_event_id=task.authorization_event_id,
                        actor_id=self.shop_actor,
                        at_time=self.current_time,
                    )
                elif task.kind is TaskKind.RESTORATION:
                    self.ledger.confirm_restoration(
                        task.assembly_id, actor_id=self.shop_actor, at_time=self.current_time
                    )
                elif task.kind is TaskKind.STOCK_RETURN:
                    self.ledger.return_removed_part(
                        task.part_id,
                        return_event_id=task.authorization_event_id,
                        assembly_id=task.assembly_id,
                        slot_id=task.slot_id,
                        actor_id=self.shop_actor,
                        at_time=self.current_time,
                    )
                self._close_segment(task_id, "completed")
                runtime.status, runtime.finished_at = "finished", self.current_time
                self._sync_work_evidence()
                for part in runtime.locked_parts:
                    self._refresh_part_lock(part)
                for event in emitted:
                    self.engine.append(event)
                    self._schedule_fact(event)
                self.log.append(
                    {
                        "at_time": self.current_time,
                        "action": "completed",
                        "task_id": task_id,
                        "emitted_event_ids": [e.event_id for e in emitted],
                    }
                )
        for task_id, runtime in self.state.items():
            if (
                runtime.status == "processing"
                and runtime.remaining > 0
                and any(
                    not any(
                        left <= self.current_time < right
                        for left, right in self.resources[resource].windows
                    )
                    for resource in runtime.resources
                )
            ):
                self._close_segment(task_id, "resource_pause")
                runtime.status = "paused"
                runtime.generation += 1
                self.log.append(
                    {
                        "at_time": self.current_time,
                        "action": "pause",
                        "task_id": task_id,
                        "trigger_event_id": None,
                        "trigger_event_ids": [],
                        "marginal_trigger_event_ids": [],
                    }
                )
        for delivery in self.scenario.deliveries:
            if self._delivered(delivery):
                self.order_completion.setdefault(delivery.order_id, self.current_time)
                self.order_first_completion.setdefault(delivery.order_id, self.current_time)
            else:
                self.order_completion.pop(delivery.order_id, None)
        if self.current_time >= self.scenario.horizon:
            self.done, self.terminal_reason = True, "horizon"
        elif (
            self.current_time >= self.scenario.observation_end
            and all(
                not t.required or self.state[t.task_id].status == "finished" for t in self.scenario.tasks
            )
            and all(self._delivered(d) for d in self.scenario.deliveries)
        ):
            self.done, self.terminal_reason = True, "completed"

    def _delivered(self, delivery):
        if any(self.state[t].status != "finished" for t in delivery.terminal_tasks):
            return False
        for assembly_id in delivery.assembly_ids:
            allocation = self.ledger.allocations.get(assembly_id)
            if (
                allocation is None
                or allocation.state != "installed"
                or not self.ledger.readiness(assembly_id, self.current_time).allowed
            ):
                return False
        if (
            delivery.acceptance_event_ids or delivery.acceptance_requirement_ids
        ) and not self._acceptance_evidence(delivery):
            return False
        return True

    def _acceptance_evidence(self, delivery):
        if delivery.acceptance_requirement_ids:
            from .evidence import acceptance_report

            report = acceptance_report(self.engine, delivery, self.current_time)
            return tuple(report["evidence"]) if report["allowed"] else ()
        if not delivery.acceptance_event_ids or any(
            a not in self.ledger.allocations for a in delivery.assembly_ids
        ):
            return ()
        contexts = [
            (self.engine.parts[p], self.engine.assemblies[a], self.engine.context(a, slot)[1])
            for a in delivery.assembly_ids
            for slot, p in self.ledger.allocations[a].assignments
        ]
        matched = tuple(
            dict.fromkeys(
                e
                for part, assembly, slot in contexts
                for e in self.engine.matching(
                    self.engine.snapshot(self.current_time), part, assembly, slot
                )
            )
        )
        if not contexts:
            order = self.engine.orders[delivery.order_id]
            matched = tuple(
                e
                for e in self.engine.snapshot(self.current_time)
                if order.order_id in e.scope.order_ids
                and not (
                    e.scope.part_ids
                    or e.scope.batch_ids
                    or e.scope.assembly_ids
                    or e.scope.requirement_ids
                )
                and (
                    not e.scope.configuration_ids or order.configuration_id in e.scope.configuration_ids
                )
            )
        evidence = self.engine.unrevoked(matched)
        ancestors = set(delivery.terminal_tasks)
        pending = list(ancestors)
        while pending:
            for predecessor in self.tasks[pending.pop()].predecessors:
                if predecessor not in ancestors:
                    ancestors.add(predecessor)
                    pending.append(predecessor)
        changed_at = max(
            [0.0]
            + [self.ledger.allocations[a].replaced_at or 0.0 for a in delivery.assembly_ids]
            + [self.ledger.allocations[a].installed_at or 0.0 for a in delivery.assembly_ids]
            + [
                self.state[t].finished_at or 0.0
                for t in ancestors
                if self.tasks[t].kind
                not in {TaskKind.DELIVERY, TaskKind.RESTORATION, TaskKind.STOCK_RETURN}
            ]
            + [
                e.effective_at
                for part, _, _ in contexts
                for e in self.engine.physical_rework_events(part.part_id, self.current_time)
            ]
            + [
                self.engine.physical_change_time(part.part_id, self.current_time) or 0.0
                for part, _, _ in contexts
            ]
            + [e.effective_at for e in matched if e.kind is EventKind.REWORK_COMPLETED]
        )
        return tuple(
            e
            for e in evidence
            if e.event_id in delivery.acceptance_event_ids
            and e.kind is EventKind.FINAL_ACCEPTANCE
            and self.engine.evidence_time(e) >= changed_at
        )

    def observable_state(self):
        return {
            "time": self.current_time,
            "tasks": {
                key: {
                    "status": value.status,
                    "remaining": value.remaining,
                    "finished_at": value.finished_at,
                }
                for key, value in self.state.items()
            },
            "busy_resources": dict(self.busy),
            "part_locks": dict(self.part_locks),
            "assignments": self.ledger.assignments_at(self.current_time),
            "known_event_ids": [
                e.event_id
                for e in self.engine.events
                if e.known_at <= self.current_time and e.occurred_at <= self.current_time
            ],
            "legal_actions": self.actions(),
        }

    def impact_report(self, event_id, at_time=None, *, transition="effective", combination_limit=None):
        from .impact import event_impact

        return event_impact(
            self, event_id, at_time, transition=transition, combination_limit=combination_limit
        )

    def impact_reports(self, *, include_initial=False):
        initial = {event.event_id for event in self.scenario.initial_events}
        return [
            self.impact_report(identity, transition=transition)
            for (identity, transition), boundary in sorted(
                self._impact_snapshots.items(), key=lambda item: (item[1].at_time, item[0])
            )
            if include_initial or transition == "expired" or identity not in initial
        ]

    def metrics(self):
        valid = {d.order_id: self._delivered(d) for d in self.scenario.deliveries}
        completion = {oid: self.order_completion.get(oid) if valid[oid] else None for oid in valid}
        tardiness = sum(
            o.priority
            * max(
                0.0,
                (completion[o.order_id] if completion[o.order_id] is not None else self.scenario.horizon)
                - o.due_time,
            )
            for o in self.scenario.catalog.orders
            if o.due_time is not None
        )
        makespan = max([0.0] + [s.finished_at for s in self.state.values() if s.finished_at is not None])
        if not all(valid.values()) or any(
            t.required and self.state[t.task_id].status != "finished" for t in self.scenario.tasks
        ):
            makespan = max(makespan, self.scenario.horizon)
        return {
            "order_completion": completion,
            "order_valid": valid,
            "order_first_completion": dict(self.order_first_completion),
            "unfulfilled_orders": sum(not v for v in valid.values()),
            "unfinished_required_tasks": sum(
                t.required and self.state[t.task_id].status != "finished" for t in self.scenario.tasks
            ),
            "weighted_tardiness": tardiness,
            "makespan": makespan,
            "plan_changes": self.plan_changes,
            "quality_pauses": sum(row["end_reason"] == "quality_pause" for row in self.segments),
            "terminal_reason": self.terminal_reason,
        }

    def blockers(self, sample_limit=20):
        from .evidence import required_results

        visible = self.engine.snapshot(self.current_time)
        visible_ids = {e.event_id for e in visible}
        tasks = []
        for task in self.scenario.tasks:
            runtime = self.state[task.task_id]
            if runtime.status == "finished":
                continue
            row = {
                "task_id": task.task_id,
                "kind": task.kind.value,
                "state": runtime.status,
                "unfinished_predecessors": [
                    p for p in task.predecessors if self.state[p].status != "finished"
                ],
                "release_time": task.release_time,
                "current_gate_satisfied": self._gate(task),
                "authorization_visible": (
                    task.authorization_event_id is None or task.authorization_event_id in visible_ids
                ),
                "physical_access": [
                    {
                        "part_id": p,
                        "locked_by_task": self.part_locks.get(p),
                        "access_allowed": self._can_access(task, p),
                    }
                    for p in self._parts_for(task, runtime.assignments)
                ],
                "quality_requirements": [
                    {
                        "part_id": n.part_id,
                        "verdict": self.engine.qualify(
                            n.part_id, n.assembly_id, n.slot_id, self.current_time
                        ).to_dict(),
                    }
                    for n in task.quality_needs
                ],
                "resource_options": [
                    {
                        "resources": list(bundle),
                        "occupied": {r: self.busy[r] for r in bundle if r in self.busy},
                        "calendar_covers_remaining": all(
                            self.resources[r].covers(
                                self.current_time, self.current_time + runtime.remaining
                            )
                            for r in bundle
                        ),
                    }
                    for bundle in task.resource_options
                ],
            }
            if task.required_result_rule_ids or task.required_result_requirement_ids:
                row["required_signed_results"] = required_results(self.engine, task, self.current_time)
            if task.kind is TaskKind.ASSEMBLY:
                assembly = self.engine.assemblies[task.assembly_id]
                pools, role_rows = [], {}
                truncated = False
                for slot in assembly.slots:
                    matching = [
                        p
                        for p in self.scenario.catalog.parts
                        if p.item_id in self.engine.use_rules[slot.use_rule_id].item_ids
                    ]
                    role_rows[slot.slot_id] = [
                        {
                            "part_id": p.part_id,
                            "manufactured_and_arrived": self._part_present(p.part_id),
                            "quarantined": p.part_id in self.ledger.quarantined_parts,
                            "owner_order_id": self.ledger.order_bindings.get(p.part_id),
                            "shared_pool": p.shared_pool,
                            "quality": self.engine.qualify(
                                p.part_id, task.assembly_id, slot.slot_id, self.current_time
                            ).to_dict(),
                        }
                        for p in matching[:sample_limit]
                    ]
                    truncated |= len(matching) > sample_limit
                    pools.append(
                        [
                            p.part_id
                            for p in matching
                            if self._part_present(p.part_id)
                            and self.engine.qualify(
                                p.part_id, task.assembly_id, slot.slot_id, self.current_time
                            ).allowed
                        ]
                    )
                rejected = []
                previous = self.ledger.allocations.get(task.assembly_id)
                candidates = (
                    [previous.mapping()]
                    if previous and previous.frozen
                    else (
                        dict(zip((s.slot_id for s in assembly.slots), parts))
                        for parts in itertools.product(*pools)
                    )
                )
                examined = 0
                for mapping in candidates:
                    examined += 1
                    if examined > sample_limit:
                        truncated = True
                        break
                    quality = self.engine.check_combination(task.assembly_id, mapping, self.current_time)
                    if not quality.allowed:
                        rejected.append({"assignments": mapping, "quality": quality.to_dict()})
                        continue
                    owners = {
                        p: a.assembly_id
                        for a in self.ledger.allocations.values()
                        for _, p in a.assignments
                    }
                    releases = tuple(
                        sorted(
                            {
                                owners[p]
                                for p in mapping.values()
                                if p in owners and owners[p] != task.assembly_id
                            }
                        )
                    )
                    if previous and previous.frozen:
                        continue
                    try:
                        self.ledger.clone().allocate(
                            {task.assembly_id: mapping},
                            actor_id=self.planner_actor,
                            at_time=self.current_time,
                            release_reservations=releases,
                        )
                    except AllocationError as exc:
                        rejected.append(
                            {
                                "assignments": mapping,
                                "allocation_blocker": str(exc),
                                "required_source_orders": {
                                    p: self.ledger.order_bindings.get(p) for p in mapping.values()
                                },
                                "destination_order": assembly.order_id,
                            }
                        )
                row.update(
                    {
                        "role_candidates": role_rows,
                        "rejected_candidate_allocations": rejected,
                        "diagnostics_truncated": truncated,
                    }
                )
            tasks.append(row)
        deliveries = []
        for delivery in self.scenario.deliveries:
            if self._delivered(delivery):
                continue
            deliveries.append(
                {
                    "order_id": delivery.order_id,
                    "unfinished_terminal_work": [
                        t for t in delivery.terminal_tasks if self.state[t].status != "finished"
                    ],
                    "assembly_readiness": {
                        a: self.ledger.readiness(a, self.current_time).to_dict()
                        for a in delivery.assembly_ids
                    },
                    "permitted_final_acceptance_ids": list(delivery.acceptance_event_ids),
                    "visible_final_acceptance_ids": [
                        identity for identity in delivery.acceptance_event_ids if identity in visible_ids
                    ],
                    "note": "Current fulfilment lacks required work, valid material/assembly qualification or applicable final acceptance; no global infeasibility claim.",
                }
            )
        return {"at_time": self.current_time, "tasks": tasks, "deliveries": deliveries}


def select_rule_action(env: RecoveryEnv, rule="delivery") -> DispatchAction:
    actions = env.dispatch_actions()
    if not actions:
        return DispatchAction.wait()

    def score(action):
        task = env.tasks[action.task_id]
        order = env.engine.orders.get(task.order_id or "")
        due = order.due_time if order and order.due_time is not None else math.inf
        duration = env.state[action.task_id].remaining
        restoration = task.kind in {
            TaskKind.REWORK,
            TaskKind.INSPECTION,
            TaskKind.REPLACEMENT,
            TaskKind.RESTORATION,
        }
        previous = env.ledger.allocations.get(task.assembly_id)
        assignment_change = bool(
            previous is not None
            and action.assignments
            and previous.mapping() != dict(action.assignments)
        )
        if rule == "spt":
            return (duration, due, action.task_id, action.assignments, action.resources)
        if rule == "fifo":
            return (task.release_time, action.task_id, action.assignments, action.resources)
        if rule != "delivery":
            raise ValueError(f"Unknown rule {rule}")
        return (
            due,
            not restoration,
            duration,
            assignment_change,
            len(action.release_reservations),
            action.task_id,
            action.assignments,
            action.resources,
        )

    return min(actions, key=score)


def run_rule(env: RecoveryEnv, rule="delivery", max_steps=100000):
    steps = 0
    while not env.done:
        if steps >= max_steps:
            raise RuntimeError("Decision limit reached; no result may be reported as complete.")
        env.step(select_rule_action(env, rule))
        steps += 1
    return {
        "metrics": env.metrics(),
        "evaluation_time": env.current_time,
        "segments": list(env.segments),
        "actions": list(env.log),
        "steps": steps,
        "events": env.engine.events,
        "ledger": env.ledger.history,
        "blockers": env.blockers(),
    }
