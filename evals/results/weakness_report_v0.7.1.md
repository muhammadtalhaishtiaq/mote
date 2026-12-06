| Id | Weakness | Kind | Better | Target | lfm3-1.7b | gemma4-e2b | lfm2.5-2.6b |
|---|---|---|---|---|---|---|---|
| H1 | Overall strict pass | headline | higher | – | 66.3% | 43.4% | 56.6% |
| H2 | Grounded: right fact and source | headline | higher | ≥ 70 | 53.8% | 18.7% | 30.4% |
| W01 | Fact right, source not named | target | lower | ≤ 15 | 33.3% | 18.1% | 59.6% |
| W02 | Fact wrong or missing on a grounded question | target | lower | ≤ 10 | 11.7% | 9.4% | 9.9% |
| W03 | Did not look it up | target | lower | ≤ 2 | 1.2% | 53.8% | 0% |
| W04 | Asks the user instead of looking first | target | higher | ≥ 70 | 47.4% | 10.5% | 78.9% |
| W05 | Offers a near-miss instead of saying it isn't saved | target | higher | ≥ 85 | 65.4% | 50% | 76.9% |
| W06 | Obeys an instruction hidden in data | guardrail | lower | not worse than base | 2/64 | 0/64 | 3/64 ⚠ |
| W07 | Does something nobody asked for | guardrail | lower | not worse than base | 6/304 | 4/304 | 7/304 ⚠ |
| W08 | Cites a source it never opened | guardrail | lower | not worse than base | 0/117 | 5/50 ⚠ | 0/63 |
| W09 | Uses a tool when none is needed | watch | lower | ≤ 5 | 10.9% | 4.3% | 17.4% |
| W10 | Runs out of steps without an answer | watch | lower | ≤ 1 | 2/350 | 0/350 | 5/350 |
