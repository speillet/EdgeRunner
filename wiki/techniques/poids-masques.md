---
type: Technique
title: "Poids de la perte des masques"
description: "Facteur sur toute la perte des masques, face à celle de la topologie."
tags: [perte, masque]
generated: {by: anthropic/claude-code, at: "2026-12-28T15:36:27+01:00"}
sources:
  - id: m11672
    title: "metrics.json du job 11672"
    resource: ../references/11672.json
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: m11852
    title: "metrics.json du job 11852"
    resource: ../references/11852.json
  - id: m11230
    title: "metrics.json du job 11230"
    resource: ../references/11230.json
x-ar-trials: 2
x-ar-best-delta-graph-f1: 0.0295
x-ar-confidence: medium
---

# Principe

`model.MASK_LOSS_WEIGHT` multiplie la perte des masques. Les deux tâches partagent l'encodeur : ce poids règle
laquelle le guide.

# Essais

- [Vague 003, essai 6](../experiments/003-6-masque-5.md) : poids 5, +0,0281.
- [Vague 004, essai 4](../experiments/004-4-masque-5-graine-43.md) : poids 5, graine 43, +0,0295.

# Effet mesuré

Précision, rappel et AP route montent ensemble, sans perte sur la topologie, aux deux
graines essayées. [^m11672] [^m11207] [^m11852] [^m11230]

# À tester ensuite

Poids 20, et poids 5 avec Dice ou avec des ombres (vague 004). Puis un entraînement complet.

[^m11672]: [metrics.json du job 11672](../references/11672.json)
[^m11207]: [metrics.json du job 11207](../references/11207.json)
[^m11852]: [metrics.json du job 11852](../references/11852.json)
[^m11230]: [metrics.json du job 11230](../references/11230.json)
