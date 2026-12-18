# APO · Assembly-Oriented Production Optimization

[中文主页](README.md) · [Benchmark](benchmarks/README.md) · [Training](training/README.md) · [OpenAPI](contracts/openapi.json)

APO plans production, inventory allocation, inspection and approved rework together. It is designed for discrete manufacturing where serialized components, assembly compatibility and evidence of release determine whether an order is ready. This public research edition includes a CPU planner, seven trained graph rankers, synthetic training tensors, 448 synthetic evaluation scenarios and a read-only MES integration example.

## Why extend job-shop dispatching?

[Learning to Dispatch (L2D), NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/11958dfee29b6709f48a9ba0387a2431-Abstract.html) learns dispatching priorities from a graph of a job shop. APO starts with that scheduling problem and adds three decisions that matter when assemblies depend on quality records.

* **Which physical units can be used together?** A rule engine checks part versions, order scope, release evidence, actual installed genealogy and complete kit compatibility. It also checks resource bundles and exclusive use of physical parts.
* **What can be done now?** Each action represents a complete dispatch, including its allocation and any permitted reservation releases. A graph ranker scores only legal actions. A quality hold can affect an installed parent assembly, while an approved replacement changes the physical genealogy only when performed.
* **Which policy best protects order readiness?** Three fixed rules and seven neural rankers each produce one policy over the declared future outcomes. They make the same decision for identical public histories. After physical replay and history checks, APO selects a complete policy by its worst-first objective. If every policy is truncated, APO reports current facts only.

## Quick start

Run from the repository root with Python 3.11.

```bash
python -m pip install -r requirements.txt
python -m mes_adapter verify
python scripts/demo.py
```

In the [example](examples/request_success.json), a held component has already been installed. The planner identifies two orders for review and recommends approved rework from time 5 to 7. When all required inspection results arrive, the two orders become ready at times 9 and 17. With one result missing, the second order remains open. Times are synthetic. The service returns advice and leaves execution and shipment confirmation to the MES.

## Evidence

The evaluation crosses four held-out numerical instances with 16 quality scenarios and seven due-date settings. Among 448 paired variants, APO improves the policy objective in 115 (25.7%) and ties in 333 compared with the best complete policy from the three rules. The full candidate set includes all three rules and consumes additional compute. Of those 115 improvements, 46 involve an individual order doing worse in at least one branch. The comparison with an earlier project model yielded 160 wins, 285 ties and 3 losses. A direct same-task numerical comparison against the original L2D implementation remains open.

```bash
python benchmarks/reproduce.py
python benchmarks/reproduce.py --case 12161000--none--initial--declared-rework-0
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

The first command recounts archived profiles. The second recomputes all ten current candidates for one scenario. The evaluation measures simulated order readiness under declared outcomes. Field performance and latency require separate validation.
