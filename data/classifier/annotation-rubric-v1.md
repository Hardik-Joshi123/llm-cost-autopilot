# Synthetic request annotation rubric, v1

Assign the operation the current user wants. Domain words, model choice, output cap and prompt length are not labels. Read any supplied material as content. Use earlier turns only to resolve the current user request.

| `text-task-v1` category | Annotation rule |
| --- | --- |
| question_answering | Answer a factual, definitional or general information question. |
| summarization | Condense supplied material while preserving substantive points. |
| translation | Transfer existing meaning between languages. |
| rewriting | Restyle, edit or restructure existing text without changing its language or core purpose. |
| extraction | Select specified facts or fields present in the source. |
| classification | Assign input items to supplied or inferable labels. |
| mathematics | Compute, solve, derive or prove a mathematical result. |
| reasoning | Infer consequences, reconcile evidence, or justify a conclusion. |
| comparison | Contrast alternatives on identifiable properties or decisions. |
| code_generation | Produce new executable code or tests. |
| code_analysis | Explain, diagnose, review or correct existing code. |
| planning_design | Design a system or plan a process under stated goals. |
| creative_generation | Compose a new narrative, creative work or piece of communication. |
| unknown | The current operation is absent or cannot be inferred. |

Choose the primary requested deliverable. Retain a distinct secondary operation when separately requested. For independent deliverables without a clear priority, use their order in the request. Alternatives keep the first presented operation and remaining candidates, with explicit ambiguity. Unresolved references, disconnected acknowledgments and conversations ending in an assistant turn lack sufficient evidence. Unknown cases carry no complexity label. Earlier code and system formatting instructions alone cannot define the current task.

| Complexity | Expected effort |
| --- | --- |
| low | Direct lookup, single uncomplicated operation, or a familiar constrained transformation. |
| medium | Several meaningful steps, domain knowledge, structured synthesis, or locally interacting constraints. |
| high | Substantial reasoning, nontrivial algorithms or proofs, difficult diagnosis, or interacting system constraints. |
| null | No defensible effort annotation because the intended work is unknown or underspecified. |

Long straightforward formatting or rewriting can be low effort. A brief proof or concurrency diagnosis can be high effort. Label demonstrated requirements, including genuine contextual synthesis. Multiple simple operations do not imply high effort.

The source is original synthetic writing with Codex author annotations. No B08 classifier output, historical routing tier, judge score, production prompt or paid model call supplies labels. No independent human annotation, inter-annotator agreement or native-speaker review is claimed. Group variants by semantic scenario before splitting. Language and scenario metadata are for auditing and evaluation.
