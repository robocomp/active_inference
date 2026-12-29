# Object colours: more than one per object, named as people name them

Status: DRAFT for the owner, 2026-12-29 (asked for the same day: "colour: yes, do it"). Nothing is built.
Components: `retina`, `common/appearance_belief`, `countable_concept`, `ltom_agent`, `language_agent`. Extends `2026-11-10-object-colour-design.md`.

## Why

Live, 12-29: with `Concept.AppearanceEnabled` on, the potted plant (dark green leaves, brown pot) was "black", p 0.64. Measured on the image, as
RGB in 0..1: leaves (0.29, 0.33, 0.24), pot (0.39, 0.29, 0.25). Two causes:

1. Retina sends ONE colour per mask, the median. Leaves and pot blend into a dark, almost grey tone that belongs to neither.
2. Each word is one vivid reference colour with the same width. The leaves are close to neutral in hue, so "black" is nearer than "green" (0.15, 0.60, 0.20).

## Goal

"What colour is the potted plant?" → "green and brown". One-colour objects keep today's answers. An object nobody has measured stays "not measured".
Not a goal: colour in the fit, in existence or in association beyond what reads `color_name` today; naming materials or patterns; new words.

## Approaches

- **A. Name each image cell, then count (recommended).** Retina already splits a mask into cells. Each cell gets the probability of each of the 12
  words, and the mask sends the 12 shares. The object holds a belief over shares. No matching of "colour 1" and "colour 2" between frames is needed.
- B. Keep one mean colour and only widen the words. Smallest change; the plant's blend stays a colour that is nowhere on the plant.
- C. Two or three colour clusters per object. Keeps exact tones, but clusters must be matched between frames and their number chosen.

## The model

- **Words.** P(word | RGB) is a table from the xkcd colour survey (2010), in which people typed names for random screen colours. Answers ending in one
  of our 12 words count for it ("dark green" → green; gray = grey). Dull shades are covered because people named them. The table replaces the 12
  reference colours and their two widths; no number in it is ours except the smoothing of cells with few answers.
- **Frame.** For mask cell c with colour x_c: q_c(k) = P(k | x_c). The frame's shares are the mean of q_c over the inner cells.
- **Object.** Shares θ ~ Dirichlet(α), starting flat. A frame adds its shares times its effective number of cells, with the existing cap (16), because
  cells of one frame share light and view. The existing two mechanisms stay: a frame counts by its probability of showing this object and not a
  foreign surface, and α relaxes towards flat with time.
- **What is said.** The set of one, two or three words with the highest posterior, given that a cell of a one-colour object gets a wrong word at a
  rate e. e is measured on one-colour chairs that are not used in the acceptance, not chosen. The set's probability is published with it.

## Data on the graph

Two new attributes in cortex, so **the owner has to reinstall cortex** before anything compiles: `mask_color_terms` (12 numbers per mask) and
`color_shares` (12 numbers per object, also kept by the long-term memory). `color_name` stays and holds the largest word, so today's readers work
unchanged. The chat says all the words of the set, and a question about "the green plant" matches any of them. The mesh tint is not touched.

## Limits

- The survey's colours were shown on a screen, not on lit objects. Brightness still depends on the light: an object in deep shade can be named darker.
- "Olive", "beige" and "turquoise" are not among our 12 words; such colours come out as the nearest word at a lower probability.
- Thin or small objects may have no inner cell, and stay "not measured".

## Before building: one check, about a minute

Get the survey's raw answers and build the table. The processed list is public domain; the terms and the present location of the RAW file are not
confirmed yet, and if it cannot be used this design returns to the owner. Then read P(word) at the two measured colours above. The leaves must come
out green and the pot brown, each as the most probable word. If not, the table does not solve the case and nothing is built.

## Acceptance, fixed now: one run, a report, closed

1. The plant is "green and brown", or "green" alone if the pot is not in view.
2. The chairs of the world keep their colour names of the chair agent today (magenta, yellow), each as a single word.
3. No name changes more than once after the first ten seconds in view.
4. Retina's rate stays within one standard deviation of today's.

Then colour is switched on for the learned classes and in the class generator's template.
