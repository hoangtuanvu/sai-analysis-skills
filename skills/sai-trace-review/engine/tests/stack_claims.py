"""What the stack catalog's agent-optimization entries say, word for word: test_stacks.py holds stacks.yaml to it.

The refresh of 2026-11-27 re-read NeMo Relay, NeMo Compass, NeMo Eval Author, NeMo Fabric, NeMo Switchyard and the
NemoClaw agent-optimization blueprint on NVIDIA's public pages, and its review fixes of 2026-11-28 corrected six of their
texts. Each text below is a claim, and a claim that says something else is another claim: a test that looked for keywords
let five edits that change the meaning through (an "even with" turned into "unless", a "doesn't choose" into "chooses",
Nemotron 3.5 Super VL into Ultra, a private task into a published one, a held-out set into a development one). So every
`what`, `signal`, `how` and `not_for` line of the six entries is held whole, in the file's order: to change a claim is to
change it here too, and a review reads the two beside the page that gives it. Public NVIDIA material only: no trace or
customer is involved.

Each entry holds its `name`, its NVIDIA label (`maturity`), its main page (`doc`) with that page's title, its `what`,
its fits as (problem, signal, how), its `not_for` lines and its sources as (title, url, date, how the date was read).
"""

CLAIMS = {
    "nemo-relay": {
        "name": "NVIDIA NeMo Relay (formerly NeMo Flow)",
        "maturity": "beta",
        "doc": "https://docs.nvidia.com/nemo/relay/about-nemo-relay/overview",
        "doc_title": "NeMo Relay overview",
        "what": ("Agent execution runtime that wraps tool and LLM calls in scopes, lifecycle events and "
                 "middleware, and exports OpenTelemetry, ATIF and ATOF traces; the named successor for the NeMo "
                 "Agent Toolkit's observability, middleware and governance."),
        "fits": [
            ("observability",
             ("Traces can't attribute time to a step: `untraced-gap` fires, tool spans are missing, or there is "
              "no `session_id` to tell where a session starts and ends, so cost and failures can't be assigned."),
             ("Instrument the agent with Relay's managed tool and LLM calls; its observability plugin exports "
              "OpenTelemetry traces, logs and metrics, ATIF trajectories or ATOF events (LangChain, LangGraph, "
              "Deep Agents and OpenClaw integrations).")),
            ("observability",
             ("A LangChain Deep Agents agent whose traces leave out a delegated subagent's own model and tool "
              "calls, or show time in a delegation step with no spans of its own (`untraced-gap`)."),
             ("Build the agent with add_nemo_relay_integration and pass NemoRelayDeepAgentsCallbackHandler as a "
              "callback: the middleware captures model and tool calls (dictionary subagents' too) and, best "
              "effort, skill loads; the handler adds orchestrator and subagent scopes and human-in-the-loop "
              "interrupts.")),
            ("tool-calling",
             "`repeated-tool-calls` or blind retries after tool errors, with no policy around tool calls.",
             ("Relay middleware can block, sanitize, transform, route, retry or replace tool and LLM calls in "
              "one place.")),
            ("prefix-cache",
             ("`low-cache` on a hosted provider that supports prompt caching, with a stable prefix but no cache "
              "breakpoints set."),
             ("The Adaptive plugin's Adaptive Cache Governor plans provider-specific prompt-cache breakpoints "
              "(its provider setting takes anthropic or openai; passthrough, the default, translates no hints), "
              "rolled out as a configuration change.")),
            ("safety",
             ("`pii-in-trace`: personal data sits in captured prompts, tool arguments or tool results, and the "
              "traces are exported to a backend or shared for review."),
             ("Its pii_redaction plugin redacts, removes, masks or hashes values in observability events before "
              "subscribers and exporters receive them, and a trajectory_context preset removes conversational "
              "content. The provider and the application still receive real values.")),
        ],
        "not_for": [
            ("Production paths that need a stable 1.0 release: NVIDIA calls it beta software, its latest stable "
             "release is 0.x (0.11.2, 2026-11-20), and 1.0.0-rc.1 (2026-11-25) is a pre-release."),
            "Customers whose existing tracing already answers the review's questions.",
            ("A model API surface other than anthropic or openai: the Adaptive Cache Governor's provider "
             "setting takes only those two, plus passthrough, which translates no provider-specific hints."),
            ("Promising what Langfuse will show of Relay's traces: the Ecosystem guide lists it under "
             "compatible OTLP ingestion, where backend configuration and supported attributes vary, and Relay "
             "itself is not a dashboard."),
            ("Seeing inside a Deep Agents agent's generated general-purpose subagent, precompiled subagents or "
             "remote graphs: Relay doesn't manage the generated one's calls, and the others need Relay "
             "instrumentation of their own."),
            ("Treating its ATOF output as safe to share: it can hold sensitive prompts, responses, tool "
             "arguments and tool results, even with full payload export disabled."),
            ("Relying on its built-in PII detectors to catch everything: they match configured formats such as "
             "email addresses or API keys, not every kind of private information."),
        ],
        # (title, url, date, how its date was read): the day a page was read, or a release's own day
        "sources": [
            ("NeMo Relay overview",
             "https://docs.nvidia.com/nemo/relay/about-nemo-relay/overview",
             "2026-11-02", "search extract"),
            ("Observability — NeMo Relay",
             "https://docs.nvidia.com/nemo/relay/configure-plugins/observability/about",
             "2026-11-02", "search extract"),
            ("Adaptive — NeMo Relay",
             "https://docs.nvidia.com/nemo/relay/configure-plugins/adaptive/about",
             "2026-11-02", "search extract"),
            ("Migrate From NeMo Flow To NeMo Relay (NeMo Relay skill)",
             "https://github.com/NVIDIA/NeMo-Relay/blob/main/skills/nemo-relay-migrate-from-flow/SKILL.md",
             "2026-11-28", "read whole"),
            ("NVIDIA NeMo Relay on GitHub",
             "https://github.com/NVIDIA/NeMo-Relay",
             "2026-11-27", "read whole"),
            ("Deep Agents integration guide — NeMo Relay",
             "https://docs.nvidia.com/nemo/relay/supported-integrations/deepagents",
             "2026-11-27", "read whole"),
            ("Deep Agents quick start — NeMo Relay",
             "https://docs.nvidia.com/nemo/relay/getting-started/quick-start/deep-agents",
             "2026-11-27", "read whole"),
            ("NeMo Relay Deep Agents integration on GitHub",
             "https://github.com/NVIDIA/NeMo-Relay/tree/main/python/nemo_relay/integrations/deepagents",
             "2026-11-27", "read whole"),
            ("PII redaction plugin — NeMo Relay",
             "https://docs.nvidia.com/nemo/relay/configure-plugins/pii-redaction/about",
             "2026-11-27", "read whole"),
            ("Adaptive Cache Governor — NeMo Relay",
             "https://docs.nvidia.com/nemo/relay/configure-plugins/adaptive/acg",
             "2026-11-28", "read whole"),
            ("Ecosystem (dev docs) — NeMo Relay",
             "https://docs.nvidia.com/nemo/relay/dev/about-nemo-relay/ecosystem",
             "2026-11-28", "read whole"),
            ("Events — NeMo Relay",
             "https://docs.nvidia.com/nemo/relay/about-nemo-relay/concepts/events",
             "2026-11-28", "read whole"),
            ("NeMo Relay 0.11.2 release",
             "https://github.com/NVIDIA/NeMo-Relay/releases/tag/0.11.2",
             "2026-11-20", "release record"),
            ("NeMo Relay 1.0.0 RC 1 release",
             "https://github.com/NVIDIA/NeMo-Relay/releases/tag/1.0.0-rc.1",
             "2026-11-25", "release record"),
        ],
    },
    "nemo-compass": {
        "name": "NVIDIA NeMo Compass",
        "maturity": "preview",
        "doc": "https://github.com/NVIDIA-NeMo/nemo-compass",
        "doc_title": "NVIDIA NeMo Compass on GitHub",
        "what": ("Research-preview library that finds recurring problems in stored agent traces and evaluation "
                 "evidence and summarizes them as insights, through Compass Signals such as tool issues, cost "
                 "efficiency, user sentiment, ETHOS.md divergence and grader failures."),
        "fits": [
            ("observability",
             ("Hundreds or more traces with recurring `tool-errors`, wrong-tool or misrouted calls, of which a "
              "review samples only part."),
             ("Run Compass over the customer's stored traces to find recurring failure signatures across the "
              "full set. It reads Langfuse traces and scores (live, or v3 and v4 exports), LangSmith, MLflow, "
              "Braintrust, Intake, NeMo Gym and JSONL or ATIF files.")),
            ("prefix-cache",
             ("`low-cache` calls follow a change to the offered tool list (rulebook CX-01 or CX-03: tools "
              "reordered, added or removed between calls), and the pattern recurs across many traces, more than "
              "a review samples."),
             ("Its Cost Efficiency signal finds recurring prompt-cache misses after tools are added, removed, "
              "changed or reordered. It needs per-call cache counts, timing and the ordered tool definitions, "
              "and by default at least 3 traces showing the pattern.")),
        ],
        "not_for": [
            "Production dependencies: it is a research preview.",
            "Debugging a single trace.",
            ("Sending a customer's traces to an inference endpoint the customer hasn't approved: model-based "
             "analysis may send trace content, evaluation signals and the ETHOS.md to the configured provider, "
             "and there is no automatic redaction before analysis."),
            ("A trace store outside its source guides: others need their traces converted, and the Arize AX "
             "loader is on main, after the v0.2.2 release."),
            ("Quoting a saving from a cache-miss finding: its docs say the token counts describe previously "
             "cached tokens associated with a miss, not the saving a change would bring."),
            ("Using NVIDIA Nemotron 3.5 Lightning 30B as its analysis model: its model-access guide lists it as "
             "known to cause issues, and recommends Nemotron 3.5 Super VL instead."),
        ],
        # (title, url, date, how its date was read): the day a page was read, or a release's own day
        "sources": [
            ("NVIDIA NeMo Compass on GitHub",
             "https://github.com/NVIDIA-NeMo/nemo-compass",
             "2026-11-27", "read whole"),
            ("NeMo Compass: Analyze Langfuse traces",
             "https://github.com/NVIDIA-NeMo/nemo-compass/blob/main/docs/sources/langfuse.md",
             "2026-11-27", "read whole"),
            ("NeMo Compass: Compass Signals",
             "https://github.com/NVIDIA-NeMo/nemo-compass/blob/main/docs/compass-signals.md",
             "2026-11-27", "read whole"),
            ("NeMo Compass: Data and model access",
             "https://github.com/NVIDIA-NeMo/nemo-compass/blob/main/docs/model-access.md",
             "2026-11-27", "read whole"),
            ("NeMo Compass v0.2.2 release",
             "https://github.com/NVIDIA-NeMo/nemo-compass/releases/tag/v0.2.2",
             "2026-11-20", "release record"),
        ],
    },
    "nemo-eval-author": {
        "name": "NVIDIA NeMo Eval Author",
        "maturity": "preview",
        "doc": "https://github.com/NVIDIA-NeMo/eval-author",
        "doc_title": "NVIDIA NeMo Eval Author on GitHub",
        "what": ("Research-preview agent skills that help a coding assistant build evaluations for a custom "
                 "agent, assess existing suites and find behavior-coverage gaps, with NeMo Gym and Harbor."),
        "fits": [
            ("observability",
             "Findings with no regression test, or an eval suite that misses the failing behavior.",
             ("Three journeys: build a first Harbor or NeMo Gym suite, audit an existing suite's coverage from "
              "traces saved from eval runs, or improve it, all against the agent's ETHOS.md. An experimental "
              "loop builds a private task from trace evidence and checks it with Harbor's nop and oracle.")),
        ],
        "not_for": [
            "Model benchmarks: that is a data-model task.",
            "Production dependencies: it is a research preview.",
            ("Trusting a generated task as proof: its README says generated tasks can be too easy, and that "
             "successful validation doesn't measure the agent's performance."),
            ("A team that won't write an ETHOS.md: all three journeys review or create one describing the "
             "agent's purpose, boundaries and success criteria."),
        ],
        # (title, url, date, how its date was read): the day a page was read, or a release's own day
        "sources": [
            ("NVIDIA NeMo Eval Author on GitHub",
             "https://github.com/NVIDIA-NeMo/eval-author",
             "2026-11-27", "read whole"),
        ],
    },
    "nemo-fabric": {
        "name": "NVIDIA NeMo Fabric",
        "maturity": "unlabeled",
        "doc": "https://docs.nvidia.com/nemo/fabric/dev/about-nemo-fabric/overview",
        "doc_title": "NVIDIA NeMo Fabric Documentation",
        "what": ("One adapter interface (Rust core, CLI and Python SDK) to run and evaluate agent harnesses and "
                 "custom agents, with normalized evidence."),
        "fits": [
            ("observability",
             ("Not visible in a trace: the engagement shows the customer running or comparing several agent "
              "harnesses for evaluation, with bespoke launch code for each."),
             ("Run each harness through a Fabric adapter (Hermes Agent, LangChain Deep Agents, mini-SWE-agent, "
              "remote agents) and compare the normalized evidence.")),
            ("system-prompt",
             ("Not visible in a trace alone: a review's fix is a change to a LangChain Deep Agents agent's "
              "system prompt, a subagent's model or its middleware, and the team has no way to run the changed "
              "and the unchanged agent from one configuration."),
             ("The Deep Agents adapter maps instructions.system (replace), the selected model role "
              "(models.default, or the only one configured), declarative subagents with a model override and "
              "middleware import paths onto the agent, so each variant is one configuration that returns a "
              "normalized result.")),
            ("tool-calling",
             ("`tool-sprawl` or `idle-tools` on a Deep Agents agent: it is offered many tools it rarely or "
              "never calls, and the team has no cheap way to try a narrower tool set."),
             ("tools.enabled and tools.blocked are enforced across Deep Agents built-ins (including task), MCP "
              "tools and delegated subagents, and custom Python tools are added by import path, all in "
              "configuration.")),
        ],
        "not_for": [
            ("Serving or retrieval problems that a trace shows, and finding or writing a prompt fix: it runs "
             "and compares configured harnesses."),
            ("Testing the customer's deployed agent as it is: the remote-agent adapter normalizes only models, "
             "temperature, top_p, max_tokens and instructions.system, and leaves MCP, skills, tool policy and "
             "subagents to the remote deployment, and the Deep Agents adapter builds its own agent from "
             "Fabric's configuration."),
            ("Deep Agents outside the range its README gives for an environment-managed stack: "
             "deepagents>=0.6.12,<0.8.0."),
            ("Approval flows: its Deep Agents adapter's lifecycle can't surface and resume a LangGraph approval "
             "interrupt."),
            "Production paths that need a 1.0 dependency: its latest release is v0.7.0 (2026-11-20).",
        ],
        # (title, url, date, how its date was read): the day a page was read, or a release's own day
        "sources": [
            ("NVIDIA NeMo Fabric Documentation",
             "https://docs.nvidia.com/nemo/fabric/dev/about-nemo-fabric/overview",
             "2026-11-02", "search extract"),
            ("NVIDIA/NeMo-Fabric",
             "https://github.com/NVIDIA/NeMo-Fabric",
             "2026-11-27", "read whole"),
            ("NVIDIA NeMo Fabric LangChain Deep Agents Adapter",
             "https://github.com/NVIDIA/NeMo-Fabric/blob/main/adapters/python/deepagents/README.md",
             "2026-11-27", "read whole"),
            ("NVIDIA NeMo Fabric Remote Agent Adapter",
             "https://github.com/NVIDIA/NeMo-Fabric/blob/main/adapters/python/remote-agent/README.md",
             "2026-11-27", "read whole"),
            ("NeMo Fabric v0.7.0 release",
             "https://github.com/NVIDIA/NeMo-Fabric/releases/tag/v0.7.0",
             "2026-11-20", "release record"),
        ],
    },
    "nemoclaw-agent-optimization": {
        "name": "NVIDIA NemoClaw for Agent Optimization",
        "maturity": "preview",
        "doc": "https://build.nvidia.com/nvidia/nemoclaw-for-agent-optimization",
        "doc_title": "NVIDIA NemoClaw for Agent Optimization Blueprint",
        "what": ("Blueprint for improving an agent's accuracy and cost by iterating on its harness (prompts, "
                 "tool descriptions and routing logic): NeMo Relay captures traces, NeMo Compass surfaces "
                 "failure patterns, NeMo Eval Author builds Harbor evaluations against them, and an ETHOS.md of "
                 "intended behavior keeps the analysis and the evals aligned."),
        "fits": [
            ("observability",
             ("The customer wants a repeatable loop from traces to fixes: recurring failures, no evals, and "
              "harness changes (prompts, tool descriptions, routing) shipped without a measured check."),
             ("Adopt the blueprint's loop: run the agent in OpenShell, capture ATIF traces with Relay, find a "
              "failure pattern with Compass, turn it into a Harbor task with Eval Author, change one part of "
              "the harness and compare both arms on a held-out set.")),
            ("system-prompt",
             ("Not visible in a trace alone: a finding's fix is a rewrite of the agent's own system prompt (an "
              "instruction it breaks in several traces), and nothing measures whether the rewrite helps or "
              "breaks other behavior."),
             ("Change one part of the harness (a system prompt, a tool description, a routing rule), run both "
              "arms on Harbor tasks built from the failure, and keep the change if it passes on the held-out "
              "set. The enterprise example's measured change was to the agent's system instructions.")),
            ("tool-calling",
             ("`tool-errors` or `repeated-tool-calls` recur across traces, with wrong-tool or misrouted calls, "
              "and the fix is a tool description or a routing rule in the harness, not a model change."),
             ("Compass surfaces wrong-tool and misrouted calls in recorded runs and Eval Author writes a Harbor "
              "task for each failure; a tool-description or routing-rule change is run against the baseline and "
              "kept only if it passes on the held-out set.")),
        ],
        "not_for": [
            "Production use: its Compass and Eval Author steps are research previews.",
            ("A harness the team can't change: the page says the process applies to any open harness, and its "
             "two examples are a Hermes enterprise assistant and a LangChain Deep Agents agent."),
            ("Quoting the examples' pass rates as expected gains: the enterprise example is a focused pilot, "
             "and its results say three attempts per task don't establish statistical significance."),
            ("Treating its harness patterns as defaults: the example calls them hypotheses to test against "
             "traces, and only the approval-boundary pattern was measured."),
            ("Traces that can't go to a model endpoint: its Compass step sends trace content and the ETHOS.md "
             "to the configured inference provider."),
        ],
        # (title, url, date, how its date was read): the day a page was read, or a release's own day
        "sources": [
            ("NVIDIA NemoClaw for Agent Optimization Blueprint",
             "https://build.nvidia.com/nvidia/nemoclaw-for-agent-optimization",
             "2026-11-27", "read whole"),
            ("Build Specialized Agents on a Stack You Control with NVIDIA NemoClaw",
             "https://developer.nvidia.com/blog/build-specialized-agents-on-a-stack-you-control-with-nvidia-nemoclaw",
             "2026-11-02", "search extract"),
            ("NemoClaw Enterprise Assistant Harness Optimization",
             ("https://github.com/NVIDIA/nemoclaw-community/tree/main/examples/tools/"
              "enterprise-assistant-harness-optimization"),
             "2026-11-27", "read whole"),
            ("CAE FreeCAD Agent Harness Optimization",
             ("https://github.com/NVIDIA/nemoclaw-community/tree/main/examples/tools/"
              "cae-freecad-agent-harness-optimization"),
             "2026-11-27", "read whole"),
            ("Reusable agent-harness patterns (NemoClaw enterprise assistant example)",
             ("https://github.com/NVIDIA/nemoclaw-community/blob/main/examples/tools/"
              "enterprise-assistant-harness-optimization/docs/harness-patterns.md"),
             "2026-11-27", "read whole"),
            ("Reference experiment (NemoClaw enterprise assistant example)",
             ("https://github.com/NVIDIA/nemoclaw-community/blob/main/examples/tools/"
              "enterprise-assistant-harness-optimization/docs/results.md"),
             "2026-11-27", "read whole"),
        ],
    },
    "nemo-switchyard": {
        "name": "NVIDIA NeMo Switchyard",
        "maturity": "beta",
        "doc": "https://github.com/NVIDIA-NeMo/Switchyard",
        "doc_title": "NVIDIA NeMo Switchyard on GitHub",
        "what": ("Open-source (Apache 2.0) per-call model router (Stage, LLM Classifier, Escalation and "
                 "Composite routers) that keeps OpenAI and Anthropic API compatibility, and also runs as a NeMo "
                 "Relay plugin; its README labels the components Beta (libsy), Alpha (client, runner) and Demo "
                 "(server)."),
        "fits": [
            ("routing",
             ("Every call in a long agent loop goes to one frontier model (the same `model` on every call), "
              "including routine steps (short outputs, tool routing, file reads), and model cost dominates per "
              "trace."),
             ("Route each call between an efficient target (for example Nemotron 3.5 Lightning) and the "
              "frontier model, escalating on difficulty; it also runs as a NeMo Relay plugin. Measure cost and "
              "accuracy on the team's own traffic before quoting any saving.")),
            ("cost-throughput",
             "Model cost per trace is dominated by routine calls that a cheaper model could handle.",
             ("Pair an efficient tier with escalation on difficulty, and check the judge's own cost against the "
              "break-even offload (judge cost divided by the price gap).")),
        ],
        "not_for": [
            "Production-critical paths, given the Alpha and Demo components.",
            "Single-model mandates, or data-residency rules that exclude some targets.",
            "Short agents with few calls.",
            ("Reading the Relay plugin's quickstart as a routing example: its route is a single-target "
             "passthrough that doesn't choose between models."),
            ("Loading its Relay plugin from a source the team doesn't trust: it is a native library loaded into "
             "the Relay process, and Relay's checks cover artifact integrity, not publisher authenticity."),
        ],
        # (title, url, date, how its date was read): the day a page was read, or a release's own day
        "sources": [
            ("NVIDIA NeMo Switchyard on GitHub",
             "https://github.com/NVIDIA-NeMo/Switchyard",
             "2026-10-26", "read whole"),
            ("Route AI Agents Across Models with NVIDIA NeMo Switchyard",
             "https://developer.nvidia.com/blog/route-ai-agent-workloads-across-models-with-nvidia-nemo-switchyard/",
             "2026-08-11", "read whole"),
            ("Switchyard plugin — NeMo Relay",
             "https://docs.nvidia.com/nemo/relay/configure-plugins/switchyard",
             "2026-11-27", "read whole"),
        ],
    },
}
