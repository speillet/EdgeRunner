---
type: Experiment
title: "Vague 003, essai 2 : LR de l'encodeur × 3"
description: "LR de l'encodeur à 0,3 fois le LR de base au lieu de 0,1. Le graph F1 perd 0,039."
tags: [optimisation, encodeur, vague-003]
generated: {by: anthropic/claude-code, at: "2026-12-25T02:35:03+01:00"}
sources:
  - id: m11666
    title: "metrics.json du job 11666"
    resource: ../references/11666.json
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
x-ar-trials: 1
x-ar-job: "11666"
x-ar-commit: 7cd244b72bcfd7595ee6f3e2fd0c05360ea3f89d
---

# Changement

`ENCODER_LR_FACTOR` passe de 0,1 à 0,3.

Graine 42, 20 000 pas, branche `feat/pertes-masques`, archive `$DS/trials/ar-003-masques/003-2-encodeur`. Aux valeurs
par défaut, le commit ne change pas l'entraînement depuis celui du témoin : 11207 sert donc aussi à cette vague.
Empreinte de la config : `8b8686967ba0d403e29885fb17e89a0cece68ab99b2e8f4509e878d042341023`.

# Résultat

| Essai | Job | Graph F1 à 5 m | Précision | Rappel | AP route |
| --- | --- | ---: | ---: | ---: | ---: |
| Témoin | 11207 | 0,8159 | 0,9242 | 0,7303 | 0,6816 |
| LR encodeur × 3 | 11666 | 0,7769 | 0,9102 | 0,6776 | 0,6278 |

Écart au témoin : −0,0390, pour un seuil de bruit de 0,0035. [^m11666] [^m11207]

# Lecture

- Tout baisse, précision, rappel et AP route : l'encodeur préentraîné supporte mal un LR plus fort à ce budget.
- L'essai [avec Dice](003-3-dice-encodeur.md) perd aussi. Piste abandonnée vers le haut.

[LR de l'encodeur](../techniques/lr-encodeur.md)

[^m11666]: [metrics.json du job 11666](../references/11666.json)
[^m11207]: [metrics.json du job 11207](../references/11207.json)
