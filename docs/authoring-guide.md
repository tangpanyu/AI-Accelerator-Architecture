# Authoring Guide

## Purpose

Write a compact teaching text that explains why an accelerator is designed in a particular way and how software uses that design. Do not turn the repository into a vendor glossary, parameter catalogue, or collection of copied specifications.

## Language workflow

Use a two-layer writing process:

1. **English technical argument map:** define the central question, claims, causal chain, canonical terminology, comparison boundaries, and evidence needed. This is the source of the technical structure, not a second full textbook.
2. **Chinese teaching text:** explain the same argument naturally and completely for the reader. Preserve English technical terms where they are the canonical names. Do not translate sentence-by-sentence.

Before publishing, cross-check the Chinese text against the English argument map. Every important claim, qualifier, causal link, and limitation in the map must remain present in the teaching text.

English briefs should stay short. Their job is to preserve the logic and prevent semantic drift, not to double the reading workload.

## Default structure for a topic

Use only the sections needed to answer the topic's central question:

1. **Design pressure:** what problem or bottleneck motivates this mechanism?
2. **Mental model:** one clear diagram and a short explanation.
3. **Mechanism:** what resources exist, how data/control flows, and what constraints apply?
4. **Vendor comparison:** how NVIDIA, AMD, and Google address the same problem, where comparison is meaningful.
5. **Software consequence:** what the programmer, ISA, compiler, or runtime sees.
6. **Trade-off:** what improves, what becomes more expensive, and what remains unknown.
7. **Recap:** a short causal summary and a few self-check questions.

Do not force every topic to contain every section. Avoid repeating the same vendor introduction in every chapter.

## Three levels of depth

- **Core principle:** include in the main text when it explains a recurring design problem.
- **Representative mechanism:** explain enough detail to understand one or two important implementations.
- **Microarchitectural detail:** place in a reference note or appendix unless it changes the main design conclusion.

Do not pursue exhaustive instruction catalogues, every SKU parameter, or undocumented internal structures merely for completeness.

## Figures: source-first, redraw only when needed

**Use an existing original technical figure whenever a suitable one exists.** Do not redraw a vendor's published architecture merely to make the document visually consistent.

### Figure priority

1. **Official vendor figure:** preferred for actual hardware organization, package/die structure, block diagrams, memory hierarchy, and vendor-defined execution paths.
2. **Original research-paper figure:** preferred for published architectural proposals, dataflow, timing, and measured experimental setups.
3. **Original figure plus explanation:** if the source figure is dense, retain it and add a short annotated explanation or a separate simplified view. Do not silently replace the original.
4. **Newly drawn figure:** use only when no suitable original exists, or when the teaching task genuinely requires reorganizing information—for example, a cross-vendor comparison that no source presents in a common view.

### When an original figure is too dense

Do not force the reader to decode a full-page vendor diagram when only one mechanism matters.

Use a two-part presentation:

1. **Keep the original figure available** as the authoritative context: link to it, identify its figure number/page, and state the product generation.
2. **Create a focused teaching subfigure** that isolates the relevant path, units, or relationship. Redraw only the portion needed to explain the current point; simplify labels and remove unrelated blocks, but preserve the causal relationships and direction of data/control flow.
3. **Label the subfigure honestly**, for example: "Simplified teaching view based on [source, figure/page]; not a physical floorplan." If the simplified drawing reorganizes multiple source figures, say so.
4. **Explain what was omitted** when the omission could change interpretation. Do not imply that the subfigure is a complete chip diagram or an exact physical implementation.
5. **Keep source and interpretation separate**: the original figure establishes what the vendor published; our subfigure explains the specific concept being taught.

A simplified subfigure is often better than shrinking a dense original until its labels are unreadable. It should clarify the source, not replace or contradict it.

### How to use source figures

- Link to the original PDF/page and identify the figure number, page, source, and architecture generation.
- If embedding or copying an image into this repository, check the license and reuse terms first. Publicly accessible does not automatically mean freely redistributable.
- Preserve attribution and qualifications. Do not crop away caveats or make a source figure appear to be our own.
- For adapted figures, write **Adapted from** and link the original.
- If the source is an old architecture generation, state that scope explicitly. A historical figure can explain a concept, but must not be presented as the current implementation.

### When drawing is justified

- No suitable source figure exists.
- Several source figures must be reorganized into a genuinely comparable view.
- A dataflow or execution timeline must be reconstructed to explain relationships that the original material leaves implicit.
- The original is too dense for the immediate teaching purpose, and the original is still retained or linked alongside the simplified view.

For original diagrams, prefer clear technical styling over decorative infographic styling. Use Mermaid for simple relationships and SVG only when precise geometry, layout, or timing is necessary. Keep editable diagram source in the repository.

### Rules for every figure

- State the product and architecture generation when vendor-specific.
- Mark conceptual drawings as **schematic / not to scale**.
- Distinguish physical structure, architectural abstraction, and software-visible model.
- Label arrows as data movement, control, synchronization, or connectivity where ambiguity is possible.
- Cite factual claims in the caption or nearby text.
- Never draw an undisclosed internal structure as if it were confirmed.
- Avoid decorative stock images when a technical diagram is needed.

There is no mandatory image count. Use only figures that materially improve understanding; a chapter with one strong original figure is better than one padded with several unnecessary drawings.

## Pseudocode and real code

Pseudocode is the default in explanatory documents. It should expose ordering, dependencies, ownership, and synchronization without pretending to compile.

Real code is optional and belongs in `labs/` only when it verifies a meaningful claim or demonstrates an observable behavior. Not every chapter or topic needs code. Link to mature upstream examples rather than duplicating them.

When a lab is justified, record target hardware/generation, driver/compiler/toolkit versions, build/run steps, relevant IR/ISA or profiler output, and what the result does and does not prove.

## Evidence discipline

Distinguish evidence explicitly:

| Label | Meaning |
|---|---|
| SPEC | Official vendor documentation or architecture specification |
| PAPER | Peer-reviewed paper or technical report |
| SOURCE | Behavior visible in public source code |
| MEASURED | Direct measurement on identified hardware/software |
| MODEL | Simulation or analytical estimate |
| INFERRED | Reasoned interpretation, not directly disclosed |
| NOT DISCLOSED | Public evidence does not establish the detail |

Record architecture generation, date, and scope for numerical claims. Do not mix per-core, per-chip, per-package, per-board, and per-pod values.

## Cross-vendor comparison

For each shared design problem:
1. Explain the common problem without vendor terminology.
2. Describe the real mechanism used by each vendor where evidence exists.
3. State what is comparable and what is not.
4. Explain the design trade-off.
5. Connect the mechanism to the software interface and workload consequence.

Do not manufacture symmetry. If one vendor does not expose an equivalent public mechanism, say so.

## Writing style and size control

- Explain the mechanism before listing terminology.
- Define a term when it first becomes necessary.
- Prefer one clear original source figure and one concrete example over several decorative diagrams.
- Use tables for comparisons, not as a substitute for explanation.
- Keep the main text focused; move specialist details to linked references.
- End with: design pressure → mechanism → software consequence → trade-off.
- A chapter is complete when its central question is answered, not when every related fact has been collected.
