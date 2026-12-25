---
type: Technique
title: "LR de l'encodeur"
description: "Rapport entre le LR de l'encodeur préentraîné et le LR de base."
tags: [optimisation, encodeur]
status: deprecated
generated: {by: anthropic/claude-code, at: "2026-12-25T02:35:03+01:00"}
sources:
  - id: m11666
    title: "metrics.json du job 11666"
    resource: ../references/11666.json
  - id: m11667
    title: "metrics.json du job 11667"
    resource: ../references/11667.json
  - id: m11665
    title: "metrics.json du job 11665"
    resource: ../references/11665.json
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
x-ar-trials: 2
x-ar-best-delta-graph-f1: 0.0248
x-ar-confidence: low
---

# Principe

`ENCODER_LR_FACTOR` vaut 0,1 dans la référence, comme dans SAM-Road.

# Essais

- [Vague 003, essai 2](../experiments/003-2-encodeur.md) : 0,3 seul, −0,0390.
- [Vague 003, essai 3](../experiments/003-3-dice-encodeur.md) : 0,3 avec Dice, +0,0248. Ce gain vient de Dice : l'écart à Dice seul
  est de −0,0137.

# Effet mesuré

Un LR trois fois plus fort dégrade le modèle dans les deux essais. [^m11666] [^m11667] [^m11665] [^m11207] Piste
abandonnée vers le haut.

# À tester ensuite

Un facteur plus petit (0,05) reste ouvert, sans priorité.

[^m11666]: [metrics.json du job 11666](../references/11666.json)
[^m11667]: [metrics.json du job 11667](../references/11667.json)
[^m11665]: [metrics.json du job 11665](../references/11665.json)
[^m11207]: [metrics.json du job 11207](../references/11207.json)
