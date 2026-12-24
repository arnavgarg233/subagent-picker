# subagent-picker

Claude Code subagents usually run on the same model as your main chat, so a quick lookup can cost Opus prices. This plugin picks one of 15 model and effort options for each subagent, and gets better at it from your own jobs.

```
claude plugin marketplace add arnavgarg233/subagent-picker
claude plugin install subagent-picker@arnavgarg
```

Start a new chat and use Claude as usual. Needs Python 3.8+, nothing else.

## How it works

1. **Claude tags the job** with a difficulty from 1 to 10, the kind of work, and how bad a mistake would be.
2. **The picker compares all 15 options** (Haiku, Sonnet and Opus, from low to max) on price, waiting time and the risk of a wrong answer. The lowest total wins.
3. **Once a day it learns** what your finished jobs really cost and how long they took, and corrects its numbers.

| tag | pick on day one |
|---|---|
| `[2 other low]` | Sonnet low |
| `[3 code normal]` | Sonnet high |
| `[5 code normal]` | Opus medium |
| `[9 code high]` | Opus xhigh |

It starts from public benchmarks. Training on personal jobs reduced cost error from 2.9x to 1.8x and time error from 3.4x to 2.2x.

MIT
