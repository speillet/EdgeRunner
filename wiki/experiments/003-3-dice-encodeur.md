---
type: Experiment
title: "Vague 003, essai 3 : Dice et LR de l'encodeur × 3"
description: "Le LR plus fort de l'encodeur retire 0,014 au gain de Dice."
tags: [perte, dice, optimisation, encodeur, vague-003]
generated: {by: anthropic/claude-code, at: "2026-12-25T02:35:03+01:00"}
sources:
  - id: m11667
    title: "metrics.json du job 11667"
    resource: ../references/11667.json
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: m11665
    title: "metrics.json du job 11665"
    resource: ../references/11665.json
x-ar-trials: 1
x-ar-job: "11667"
x-ar-commit: 7cd244b72bcfd7595ee6f3e2fd0c05360ea3f89d
---

# Changement

`model.ROAD_DICE_WEIGHT` à 0,5 et `ENCODER_LR_FACTOR` à 0,3.

Graine 42, 20 000 pas, branche `feat/pertes-masques`, archive `$DS/trials/ar-003-masques/003-3-dice-enc`. Aux valeurs
par défaut, le commit ne change pas l'entraînement depuis celui du témoin : 11207 sert donc aussi à cette vague.
Empreinte de la config : `0fa3f8652b1da79a225bc09d7be2d35a428de6b4c961bfd56cba348903d31064`.

# Résultat

| Essai | Job | Graph F1 à 5 m | Précision | Rappel | AP route |
| --- | --- | ---: | ---: | ---: | ---: |
| Témoin | 11207 | 0,8159 | 0,9242 | 0,7303 | 0,6816 |
| Dice des routes | 11665 | 0,8544 | 0,9127 | 0,8031 | 0,6430 |
| Dice et LR encodeur × 3 | 11667 | 0,8407 | 0,9049 | 0,7850 | 0,6232 |

Écart au témoin : +0,0248, pour un seuil de bruit de 0,0035. [^m11667] [^m11207] [^m11665]

# Lecture

- Écart à Dice seul : −0,0137. Le LR plus fort nuit ici aussi, mais moins que sans Dice (−0,0390).
- Les deux changements ne se combinent pas : garder Dice, laisser le LR à 0,1.

[Dice des routes](../techniques/dice-routes.md), [LR de l'encodeur](../techniques/lr-encodeur.md)

[^m11667]: [metrics.json du job 11667](../references/11667.json)
[^m11207]: [metrics.json du job 11207](../references/11207.json)
[^m11665]: [metrics.json du job 11665](../references/11665.json)
