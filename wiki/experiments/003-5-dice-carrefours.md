---
type: Experiment
title: "Vague 003, essai 5 : Dice et carrefours × 4"
description: "Ajouter le poids des carrefours à Dice ne change pas le graph F1 au-delà du bruit."
tags: [perte, dice, carrefours, vague-003]
generated: {by: anthropic/claude-code, at: "2026-12-25T02:35:03+01:00"}
sources:
  - id: m11669
    title: "metrics.json du job 11669"
    resource: ../references/11669.json
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: m11665
    title: "metrics.json du job 11665"
    resource: ../references/11665.json
  - id: m11668
    title: "metrics.json du job 11668"
    resource: ../references/11668.json
x-ar-trials: 1
x-ar-job: "11669"
x-ar-commit: 7cd244b72bcfd7595ee6f3e2fd0c05360ea3f89d
---

# Changement

`model.ROAD_DICE_WEIGHT` à 0,5 et `model.KEYPOINT_LOSS_WEIGHT` à 4.

Graine 42, 20 000 pas, branche `feat/pertes-masques`, archive `$DS/trials/ar-003-masques/003-5-dicarref`. Aux valeurs
par défaut, le commit ne change pas l'entraînement depuis celui du témoin : 11207 sert donc aussi à cette vague.
Empreinte de la config : `9487b4cf004287a858297a9cb815f8047ed4d246a23eee4b4bb2b7136a3144e2`.

# Résultat

| Essai | Job | Graph F1 à 5 m | Précision | Rappel | AP route |
| --- | --- | ---: | ---: | ---: | ---: |
| Témoin | 11207 | 0,8159 | 0,9242 | 0,7303 | 0,6816 |
| Dice des routes | 11665 | 0,8544 | 0,9127 | 0,8031 | 0,6430 |
| Carrefours × 4 | 11668 | 0,8163 | 0,9167 | 0,7357 | 0,6821 |
| Dice et carrefours × 4 | 11669 | 0,8515 | 0,9109 | 0,7994 | 0,6384 |

Écart au témoin : +0,0356, pour un seuil de bruit de 0,0035. [^m11669] [^m11207] [^m11665] [^m11668]

# Lecture

- Écart à Dice seul : −0,0029, sous le seuil de bruit. Les carrefours n'apportent rien au graphe.
- Leur propre AP monte pourtant, de 0,2519 (Dice seul) à 0,2737.

[Dice des routes](../techniques/dice-routes.md), [Poids des carrefours](../techniques/poids-carrefours.md)

[^m11669]: [metrics.json du job 11669](../references/11669.json)
[^m11207]: [metrics.json du job 11207](../references/11207.json)
[^m11665]: [metrics.json du job 11665](../references/11665.json)
[^m11668]: [metrics.json du job 11668](../references/11668.json)
