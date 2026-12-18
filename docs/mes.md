# MES 联调

APO 接收一个时点的观察及其未来声明，返回当前资格、装配组合、受影响订单和已核查的排程建议。示例接口在本地计算，执行权限与实际事务由调用方持有。

## 运行与查阅结果

从仓库根目录执行以下命令。每个目录分别保存本次请求、响应以及相应的核查记录。

```bash
python -m mes_adapter validate --request examples/request_success.json --work-dir runs/validate
python -m mes_adapter analyze --request examples/request_replacement.json --work-dir runs/analysis
python -m mes_adapter plan --request examples/request_success.json --work-dir runs/plans
```

可直接查看 `runs/plans/demo-success/response.json`。`core/policy_selection.json` 记录候选排序，`core/reference_tradeoffs.json` 给出所选方案与参考策略的逐订单取舍。`core/conditional_plan.json` 保存完整条件计划。`core/current_proposals.json` 给出当前作业建议。

| 输入 | 可检查的行为 |
| --- | --- |
| [批准返工](../examples/request_success.json) | 返工与检查次序，结果齐备或缺失时的订单就绪情况 |
| [换件获批](../examples/request_approval.json) 与 [换件完成](../examples/request_replacement.json) | 比较 `child-hold` 事件的 `assigned_orders`。实际受限绑定从订单 1、2 变为订单 1，可能用途另列 |
| [暂停](../examples/request_hold.json) 与 [版本生效](../examples/request_version.json) | 比较声明中维持原状、变化持续及恢复三种分支 |
| [单节点限制](../examples/request_no_complete.json) 与 [相同观察的其他未来声明](../examples/request_no_complete_alternate.json) | 当前事实一致，预算截断时只返回资格、组合和影响 |
| [输入绑定错误](../examples/request_rejected.json) | 在推理前拒绝错误绑定 |

## 接入合同

[请求结构](../contracts/request.schema.json) · [响应结构](../contracts/response.schema.json) · [示例映射](../contracts/mes_export_mapping.example.json) · [OpenAPI](../contracts/openapi.json)

* `request_id` 与请求内容及操作类型绑定。完全相同的请求重试会返回已封存结果。更换输入或操作时使用新 ID 或独立工作目录。
* `snapshot_id` 和 `snapshot_revision` 描述一次一致的 MES 快照。`expected_snapshot_revision` 必须与请求中的版本一致。执行前由 MES 原子检查当前版本、质量批准、资源与实物占用。
* `observation` 保存已收到的实际或模拟记录。`prior_observation` 可用于验证历史接续。`conditions.observation_sha256` 是当前观察 JSON 按键排序、紧凑分隔、UTF-8 编码后计算的 SHA-256。Python 可用 `mes_adapter.service.digest(observation)` 生成。实际记录必须来自获准来源。
* `max_dispatches` 默认和上限均为 16。`max_plan_decisions` 默认 240，上限 400，按每个候选单独计。最多支持 16 个声明分支。
* 对已批准调配，核对批准范围、版本和具体物料。撤回或到期时按适用文件处理。示例中无额外条款时，限制新增调配，保留已完成绑定。新增暂停和恢复应有适用的质量记录。

## 服务与返回状态

```bash
python -m mes_adapter serve --host 127.0.0.1 --port 8765 --work-dir runs/http --config contracts/service_config.example.json
```

在另一个终端提交示例。

```bash
curl -H "Content-Type: application/json" --data-binary @examples/request_success.json http://127.0.0.1:8765/v1/plan
```

默认配置仅接收合成观察。设置环境变量 `APO_TOKEN` 后，客户端通过 Bearer 请求头传递相同令牌。工作目录保存请求及核查文件，部署方需要管理访问权限和保留期。

| 状态 | 调用方处理 |
| --- | --- |
| `validated` | 输入及绑定校验通过 |
| `current_facts_only` | 读取当前事实分析 |
| `checked_selected_whole_condition_policy` | 查看当前建议及完整条件预测，再由 MES 复核与提交 |
| `no_complete_policy` | 读取当前资格、组合及影响，候选均已截断 |
| `input_rejected` | 按输入报告修正来源、规则或绑定 |
| `runtime_failed` | 核对超时或计算错误，保留此次回执 |

## 先看规则方案

同一任务的三个规则候选都提交后，可调用 `python scripts/rule_progress.py --help` 查看独立命令参数。传入当前任务的 `core` 目录、独立新目录、调用方核准的当前观察与未来声明摘要。该工具重新核查三套规则计划，选中完整规则方案后发布 `progress_manifest.json`。它只表示三规则范围内的选择。十候选最终结果仍由 `plan` 返回。任何正式执行前都要复核当前状态。

已收到的版本与证据按实际生效范围处理。尚未获知的路线定义、估工或检验政策修订需要新观察，当前编码器会拒绝把它们直接作为未来声明。
