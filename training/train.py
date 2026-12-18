"""Train an APO ranker on anonymized, synthetic tensors with fixed group splits."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json, random, sys
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "runtime"))
from apo.model import ActivePartitionModel

FIELDS = (
    "features",
    "types",
    "edges",
    "relations",
    "edge_features",
    "action_nodes",
    "case_action_features",
)
DOMAINS = ("root", "continuation", "date", "joint")


class Stream:
    def __init__(self, rows, seed):
        self.rows = list(rows)
        self.i = len(rows)
        self.random = random.Random(seed)

    def take(self, n):
        result = []
        for _ in range(n):
            if self.i == len(self.rows):
                self.random.shuffle(self.rows)
                self.i = 0
            result.append(self.rows[self.i])
            self.i += 1
        return result


def load_domain(domain):
    rows = json.loads((HERE / (domain + ".json")).read_text(encoding="utf8"))
    with np.load(HERE / (domain + ".npz"), allow_pickle=False) as data:
        for i, row in enumerate(rows):
            graph = SimpleNamespace(**{k: torch.from_numpy(data[f"g{i}_{k}"]) for k in FIELDS})
            # The network uses the action count and the corresponding node indices.
            graph.actions = range(len(graph.action_nodes))
            row["graph"] = graph
    return rows


def rankable(row):
    return row.get("covered", True) and (
        "reference" in row or len(row["best"]) < len(row["graph"].actions)
    )


def load_data():
    train = []
    valid = []
    splits = {}
    for domain in DOMAINS:
        rows = load_domain(domain)
        for row in rows:
            if splits.setdefault(row["group"], row["split"]) != row["split"]:
                raise ValueError("Group crosses split")
        train.append([r for r in rows if r["split"] == "train" and rankable(r)])
        valid.append([r for r in rows if r["split"] == "validation"])
    if list(map(len, train)) != [60, 720, 352, 297] or list(map(len, valid)) != [40, 240, 168, 168]:
        raise ValueError("Training bundle differs")
    if len(splits) != 16 or list(splits.values()).count("train") != 12:
        raise ValueError("Invalid partition")
    return train, valid


def best_set(scores, row):
    best = row["best"]
    other = [i for i in range(len(scores)) if i not in best]
    if not row["covered"] or not best:
        raise ValueError("Require a finite continuation for every legal action")
    if not other:
        return scores.sum() * 0, scores.sum() * 0
    margin = F.softplus(scores[other].amax() - scores[best].amax() + 1.0)
    ce = torch.logsumexp(scores, 0) - torch.logsumexp(scores[best], 0)
    return margin, ce


def ranking(scores, row):
    margin, ce = best_set(scores, row)
    return margin + 0.25 * ce


def quality_loss(model, roots, continuations):
    scores = model([r["graph"] for r in roots + continuations])
    terms = []
    for r, s in zip(roots, scores):
        if r["pairs"]:
            indices = torch.tensor(r["pairs"], dtype=torch.long)
            pairs = F.softplus(s[indices[:, 1]] - s[indices[:, 0]]).mean()
        else:
            pairs = s.sum() * 0
        terms.append(ranking(s, r) + 0.1 * pairs)
    ref = [
        torch.logsumexp(s, 0) - s[r["reference"]] for r, s in zip(continuations, scores[len(roots) :])
    ]
    return torch.stack(terms).mean() + torch.stack(ref).mean()


def domain_loss(model, rows):
    scores = model([r["graph"] for r in rows])
    return torch.stack([ranking(s, r) for r, s in zip(rows, scores)]).mean()


def loss(model, streams, recipe):
    roots, continuations, dates, joint = streams
    base = quality_loss(model, roots.take(4), continuations.take(4))
    if recipe == "quality":
        return base
    four = dates.take(4)
    if recipe == "joint":
        return base + 0.5 * (domain_loss(model, four[:2]) + domain_loss(model, joint.take(2)))
    return base + int(recipe == "date") * domain_loss(model, four)


@torch.no_grad()
def validation(model, valid, recipe):
    model.eval()
    rates = []
    losses = []
    for name, rows in zip(DOMAINS, valid):
        if name == "joint" or (name == "date" and recipe == "quality"):
            break
        misses = 0
        terms = []
        for r in rows:
            if not rankable(r):
                continue
            s = model([r["graph"]])[0]
            chosen = int(s.argmax())
            if name == "continuation":
                misses += int(chosen != r["reference"])
                terms.append(float(torch.logsumexp(s, 0) - s[r["reference"]]))
            else:
                misses += int(chosen not in r["best"])
                terms.append(float(best_set(s, r)[0]))
        # The quality-only recipe counts tied quality roots in its hit rate.
        denom = len(rows) if name == "root" and recipe == "quality" else len(terms)
        rates.append(misses / denom)
        losses.append(sum(terms) / len(terms))
    return [sum(rates) / len(rates), sum(losses) / len(losses)]


def fit(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = ActivePartitionModel()
    train, valid = load_data()
    streams = [Stream(rows, args.seed + 1000 * i) for i, rows in enumerate(train)]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0)
    args.output.mkdir(parents=True, exist_ok=False)
    history = []
    best = None
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            total = 0.0
            for _ in range(args.steps):
                objective = loss(model, streams, args.recipe)
                optimizer.zero_grad()
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total += float(objective.detach())
            print(json.dumps({"epoch": epoch, "mean_loss": total / args.steps}), flush=True)
        if epoch % 8 == 0 or epoch == args.epochs:
            score = validation(model, valid, args.recipe)
            if best is None or score < best:
                best = score
                selected = epoch
                torch.save(
                    dict(
                        model_config=model.config,
                        state_dict=model.state_dict(),
                        training_seed=args.seed,
                        epoch=epoch,
                    ),
                    args.output / "best.pt",
                )
            history.append(dict(epoch=epoch, score=score))
            report = {
                "recipe": args.recipe,
                "seed": args.seed,
                "epochs": args.epochs,
                "steps_per_epoch": args.steps,
                "selected_epoch": selected,
                "validation": history,
            }
            (args.output / "report.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf8"
            )
            print(json.dumps(history[-1]), flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--recipe", choices=["quality", "date-off", "date", "joint"], default="joint")
    p.add_argument("--seed", type=int, default=109311)
    p.add_argument("--epochs", type=int, default=48)
    p.add_argument("--steps", type=int, default=180)
    p.add_argument(
        "--output", type=Path, required=True, help="New directory for best.pt and report.json"
    )
    args = p.parse_args()
    if min(args.steps, args.epochs) < 1:
        p.error("Steps and epochs must be positive.")
    fit(args)


if __name__ == "__main__":
    main()
