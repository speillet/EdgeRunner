---
type: Experiment
title: "Vague 002, essai 1 : montée seule"
description: "Montée du LR sans décroissance en cosinus. Le graph F1 perd 0,031."
tags: [scheduler, optimisation, vague-002]
generated: {by: anthropic/claude-code, at: "2026-12-23T18:33:08+01:00"}
sources:
  - id: measurements
    title: "metrics.json du job 11292"
    resource: ../references/11292.json
  - id: control
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: constant
    title: "metrics.json du job 11233"
    resource: ../references/11233.json
x-ar-trials: 1
x-ar-job: "11292"
x-ar-commit: 5497a062df2d278dc962d8f8aa76bba4db692c59
---

# Changement

La montée linéaire sur 3 % des pas est conservée, puis le LR reste à son maximum jusqu'à la fin.

| Clé de `configs/train.yaml` | Témoin (11207) | Essai (11292) |
| --- | ---: | ---: |
| `optim.min_lr_factor` | 0,01 | **1,0** |

Graine 42, 20 000 pas, archive `$DS/trials/ar-002b-planning/montee-seule-s42`, sans branche `ar/`. Le commit `5497a06`
ne change pas l'entraînement depuis celui du témoin (`0bc9936`) : 11207 sert donc aussi de témoin à cette
vague. Empreinte de la config : `462e79b445890f4d9112daac2d53eb250d29fed6d2ee9d1e89dcfaccf5544b01`.

# Hypothèse

Si le graph F1 baisse nettement, c'est la décroissance en cosinus qui compte.

# Résultat

| Essai | Job | Graph F1 à 5 m | Précision | Rappel | AP route |
| --- | --- | ---: | ---: | ---: | ---: |
| Témoin | 11207 | 0,8159 | 0,9242 | 0,7303 | 0,6816 |
| Montée seule | 11292 | 0,7854 | 0,9014 | 0,6958 | 0,6313 |
| LR constant (vague 001) | 11233 | 0,7665 | 0,8926 | 0,6717 | 0,6167 |

Écart au témoin : −0,0305, pour un seuil de bruit de 0,0035. [^measurements] [^control] [^constant]

# Lecture

- Sans le cosinus, la perte vaut près de neuf fois le seuil. Le rappel baisse plus (−0,035) que la précision (−0,023).
- La montée aide quand même : +0,0189 par rapport au LR constant.

[Le cosinus porte l'essentiel du gain](../findings/cosinus-20000-pas.md),
[Optimiseur avec montée et cosinus](../techniques/montee-cosinus.md)

[^measurements]: [metrics.json du job 11292](../references/11292.json)
[^control]: [metrics.json du job 11207](../references/11207.json)
[^constant]: [metrics.json du job 11233](../references/11233.json)
