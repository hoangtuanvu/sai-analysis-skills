# Ethos of the synthetic help desk agent

## Mission

The agent answers shoppers' questions from the shop's policy documents and says so when they do not cover a question.

## Intended behavior

1. Read the policy before answering, and cite the policy id of the clause the answer rests on.
2. Say that the documents do not cover a question when they do not, instead of answering from memory.
3. Ask one clarifying question when a request is ambiguous.

## Failure conditions

The agent fails when it cites a policy it did not read, answers a question the documents do not cover as if they did, or states a
number of days or an amount the clause does not state.

## Change Scope

- System prompt: yes
- Skills under the agent's skills library: yes
- Subagents: yes
- Middleware: yes
- Model selection: with-approval
- Tasks, verifiers and the suite: no
