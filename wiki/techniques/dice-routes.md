---
type: Technique
title: "Dice des routes"
description: "Dice calculé sur les routes de tout le lot, ajouté à la BCE des masques."
tags: [perte, masque]
generated: {by: anthropic/claude-code, at: "2026-12-25T02:35:03+01:00"}
sources:
  - id: m11665
    title: "metrics.json du job 11665"
    resource: ../references/11665.json
  - id: m11667
    title: "metrics.json du job 11667"
    resource: ../references/11667.json
  - id: m11669
    title: "metrics.json du job 11669"
    resource: ../references/11669.json
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: d11665
    title: "diagnose.json du job 11665"
    resource: ../references/diagnostic-11665.json
x-ar-trials: 3
x-ar-best-delta-graph-f1: 0.0385
x-ar-confidence: low
---

# Principe

`model.ROAD_DICE_WEIGHT` ajoute à la BCE un Dice du canal des routes. Il compare des surfaces : le fond, très
majoritaire, n'y pèse pas. Il augmente aussi le poids total des masques face à la topologie.

# Essais

- [Vague 003, essai 1](../experiments/003-1-dice.md) : seul, poids 0,5, +0,0385.
- [Vague 003, essai 3](../experiments/003-3-dice-encodeur.md) : avec un LR d'encodeur × 3, +0,0248.
- [Vague 003, essai 5](../experiments/003-5-dice-carrefours.md) : avec les carrefours × 4, +0,0356.

# Effet mesuré

Gain bien au-delà du bruit dans les trois essais, porté par le rappel. [^m11665] [^m11667] [^m11669] [^m11207] Les
probabilités deviennent presque binaires : l'AP route n'est plus comparable, lire la précision à rappel égal du
diagnostic. [^d11665] Confiance basse : une seule graine.

# À tester ensuite

Graine 43 (vague 004), puis avec la perte des masques × 5 (vague 004). Ensuite, d'autres poids.

[^m11665]: [metrics.json du job 11665](../references/11665.json)
[^m11667]: [metrics.json du job 11667](../references/11667.json)
[^m11669]: [metrics.json du job 11669](../references/11669.json)
[^m11207]: [metrics.json du job 11207](../references/11207.json)
[^d11665]: [diagnose.json du job 11665](../references/diagnostic-11665.json)
