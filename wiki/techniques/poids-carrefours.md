---
type: Technique
title: "Poids des carrefours"
description: "Facteur sur la BCE du canal des carrefours."
tags: [perte, carrefours]
generated: {by: anthropic/claude-code, at: "2026-12-25T02:35:03+01:00"}
sources:
  - id: m11668
    title: "metrics.json du job 11668"
    resource: ../references/11668.json
  - id: m11669
    title: "metrics.json du job 11669"
    resource: ../references/11669.json
  - id: m11665
    title: "metrics.json du job 11665"
    resource: ../references/11665.json
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
x-ar-trials: 2
x-ar-best-delta-graph-f1: 0.0356
x-ar-confidence: low
---

# Principe

`model.KEYPOINT_LOSS_WEIGHT` multiplie la BCE des carrefours, dont le rappel n'est que de 0,071 sur la référence.

# Essais

- Vague 003, essai 4 (job 11668, archive `003-4-carrefour`) : poids 4 seul, +0,0004, sous le bruit.
- [Vague 003, essai 5](../experiments/003-5-dice-carrefours.md) : poids 4 avec Dice, +0,0356. Tout le gain vient de Dice :
  l'écart à Dice seul est de −0,0029.

# Effet mesuré

Aucun effet mesurable sur le graph F1. [^m11668] [^m11669] [^m11665] L'AP des carrefours monte de 0,2075 à
0,2325 avec le poids seul. [^m11207]

# À tester ensuite

Rien à ce budget : le graphe se passe de meilleurs carrefours, comme le montre le peu de routes perdues faute de
nœud ([diagnostic](../findings/routes-manquees.md)).

[^m11668]: [metrics.json du job 11668](../references/11668.json)
[^m11669]: [metrics.json du job 11669](../references/11669.json)
[^m11665]: [metrics.json du job 11665](../references/11665.json)
[^m11207]: [metrics.json du job 11207](../references/11207.json)
