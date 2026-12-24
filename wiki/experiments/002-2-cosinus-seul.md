---
type: Experiment
title: "Vague 002, essai 2 : cosinus seul"
description: "Cosinus sans montée du LR. Le graph F1 perd 0,004, juste au-delà du seuil."
tags: [scheduler, optimisation, vague-002]
generated: {by: anthropic/claude-code, at: "2026-12-23T18:33:08+01:00"}
sources:
  - id: measurements
    title: "metrics.json du job 11293"
    resource: ../references/11293.json
  - id: control
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: constant
    title: "metrics.json du job 11233"
    resource: ../references/11233.json
x-ar-trials: 1
x-ar-job: "11293"
x-ar-commit: 5497a062df2d278dc962d8f8aa76bba4db692c59
---

# Changement

Le LR démarre à son maximum, puis décroît en cosinus jusqu'à 1 %.

| Clé de `configs/train.yaml` | Témoin (11207) | Essai (11293) |
| --- | ---: | ---: |
| `optim.warmup_frac` | 0,03 | **0,0** |

Graine 42, 20 000 pas, archive `$DS/trials/ar-002b-planning/cosinus-seul-s42`, sans branche `ar/`. Le commit `5497a06`
ne change pas l'entraînement depuis celui du témoin (`0bc9936`) : 11207 sert donc aussi de témoin à cette
vague. Empreinte de la config : `0196f9688ca37173212a2ee4d401d4aba159757547878627bcf4faa796dc2678`.

# Hypothèse

Si le graph F1 ne bouge pas, la montée est inutile à ce budget.

# Résultat

| Essai | Job | Graph F1 à 5 m | Précision | Rappel | AP route |
| --- | --- | ---: | ---: | ---: | ---: |
| Témoin | 11207 | 0,8159 | 0,9242 | 0,7303 | 0,6816 |
| Cosinus seul | 11293 | 0,8116 | 0,9194 | 0,7264 | 0,6740 |
| LR constant (vague 001) | 11233 | 0,7665 | 0,8926 | 0,6717 | 0,6167 |

Écart au témoin : −0,0043, pour un seuil de bruit de 0,0035. [^measurements] [^control] [^constant]

# Lecture

- La perte dépasse à peine le seuil : la montée semble utile, mais une seule graine ne suffit pas à l'affirmer.
- Le cosinus seul rattrape presque tout : +0,0451 par rapport au LR constant.

[Le cosinus porte l'essentiel du gain](../findings/cosinus-20000-pas.md),
[Optimiseur avec montée et cosinus](../techniques/montee-cosinus.md)

[^measurements]: [metrics.json du job 11293](../references/11293.json)
[^control]: [metrics.json du job 11207](../references/11207.json)
[^constant]: [metrics.json du job 11233](../references/11233.json)
