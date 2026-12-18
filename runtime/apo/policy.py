"""Infer at each fresh public state, retaining one original complete contract."""

import torch
from quality_recovery.conditional_planning import _public, public_state, planning_value
from quality_recovery.operational import _hash
from apo.actions import action_value
from apo.graph import bind

VERSION = "fixed-model-every-public-decision-mechanism-v70-1"


class PublicModelPolicy:
    def __init__(self, session, contract, model):
        bind(session, contract)
        self.contract = contract
        self.model = model
        self.observation_sha256 = session.input_hash
        self.public_end = session._env.scenario.observation_end
        self.contract_sha256 = _hash(planning_value(contract))
        self.decisions = {}
        self.calls = 0

    @torch.no_grad()
    def choose(self, env):
        public = _public(env, self.public_end)
        if (
            public.outcomes
            or public.queue
            or public.scenario.outcomes
            or public.scenario.external_events
            or public.scenario.conditional_events
        ):
            raise ValueError(
                "Every-decision inference requires the public view without private future tables."
            )
        key = _hash(public_state(public, self.public_end))
        graph = self.model.encode(public, self.contract)
        scores = self.model([graph])[0]
        if tuple(public.actions()) != graph.actions:
            raise ValueError("Complete current action identity changed during inference.")
        action = graph.actions[int(scores.argmax())]
        row = {
            "public_state_sha256": key,
            "action": action_value(action),
            "all_legal_actions": [action_value(a) for a in graph.actions],
            "scores": scores.tolist(),
            "current_time": public.current_time,
            "original_observation_sha256": self.observation_sha256,
            "original_contract_sha256": self.contract_sha256,
            "private_branch_identity_read": False,
        }
        if key in self.decisions:
            prior = self.decisions[key]
            if (
                prior["action"] != row["action"]
                or prior["all_legal_actions"] != row["all_legal_actions"]
            ):
                raise ValueError("The same public history selected a different whole action.")
        else:
            self.decisions[key] = row
        self.calls += 1
        return action

    def report(self):
        return {
            "version": VERSION,
            "calls": self.calls,
            "unique_public_histories": len(self.decisions),
            "original_observation_sha256": self.observation_sha256,
            "original_contract_sha256": self.contract_sha256,
            "contract_unchanged": self.contract_sha256 == _hash(planning_value(self.contract)),
            "decisions": list(self.decisions.values()),
            "new_training": False,
            "trained_on_every_decision": False,
            "actual_execution": False,
            "scope": "Experimental inference at every public decision using the same original declared condition set. Completed declarations remain original conditions, not new observed facts. Fresh actual observations require a fresh bound contract.",
        }
