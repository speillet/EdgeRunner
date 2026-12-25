---
type: Technique
title: "Poids de la perte des masques"
description: "Facteur sur toute la perte des masques, face à celle de la topologie."
tags: [perte, masque]
generated: {by: anthropic/claude-code, at: "2026-12-25T02:35:03+01:00"}
sources:
  - id: m11672
    title: "metrics.json du job 11672"
    resource: ../references/11672.json
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
x-ar-trials: 1
x-ar-best-delta-graph-f1: 0.0281
x-ar-confidence: low
---

# Principe

`model.MASK_LOSS_WEIGHT` multiplie la perte des masques. Les deux tâches partagent l'encodeur : ce poids règle
laquelle le guide.

# Essais

- [Vague 003, essai 6](../experiments/003-6-masque-5.md) : poids 5, +0,0281.

# Effet mesuré

Précision, rappel et AP route montent ensemble, sans perte sur la topologie. [^m11672] [^m11207] Confiance basse :
une seule graine.

# À tester ensuite

Graine 43, poids 20, et poids 5 avec Dice (vague 004).

[^m11672]: [metrics.json du job 11672](../references/11672.json)
[^m11207]: [metrics.json du job 11207](../references/11207.json)
