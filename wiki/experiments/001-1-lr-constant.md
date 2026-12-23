---
type: Experiment
title: "Vague 001, essai 1 : LR constant"
description: "Scheduler seul : LR constant à la place de la montée et du cosinus. Le graph F1 perd 0,049."
tags: [scheduler, optimisation, vague-001]
generated: {by: anthropic/claude-code, at: "2026-12-23T18:33:08+01:00"}
sources:
  - id: measurements
    title: "metrics.json du job 11233"
    resource: ../references/11233.json
  - id: control
    title: "metrics.json du témoin, job 11207"
    resource: ../references/11207.json
x-ar-trials: 1
x-ar-job: "11233"
x-ar-commit: 0bc9936807ed7bddd16b1a6fe5fea4d7152d16b0
---

# Changement

Scheduler seul. Le LR reste constant pendant tout l'entraînement (1e-3, et 1e-4 pour l'encodeur), sans
montée ni décroissance. Les deux clés changent ensemble, car elles définissent un seul planning.

| Clé de `configs/train.yaml` | Témoin (11207) | Essai (11233) |
| --- | ---: | ---: |
| `optim.warmup_frac` | 0,03 | **0,0** |
| `optim.min_lr_factor` | 0,01 | **1,0** |

Tout le reste est identique au témoin : commit `0bc9936`, graine 42, 20 000 pas, données, modèle, pertes et
augmentations. Le changement est dans la config de l'archive `$DS/trials/ar-001-optim/lr-constant-s42`, sans
branche `ar/` ni modification de code. Empreinte de la config : `3de591511fa99c91ef6625d28cdbf486d29249eb46148e028b0f89a24acd6159`.

# Hypothèse

Si le graph F1 baisse, la montée et le cosinus servent aussi à 20 000 pas en batch de 12, et pas seulement
au budget court du pilote.

# Résultat

| Essai | Job | Graph F1 à 5 m | Précision | Rappel | AP route |
| --- | --- | ---: | ---: | ---: | ---: |
| Témoin | 11207 | 0,8159 | 0,9242 | 0,7303 | 0,6816 |
| LR constant | 11233 | 0,7665 | 0,8926 | 0,6717 | 0,6167 |

Écart au témoin : −0,0494, pour un écart-type entre graines de 0,0012
([référence](000-1-reference-a40.md)). [^measurements] [^control]

# Lecture

- La baisse vaut une quarantaine de fois le bruit : la montée et le cosinus servent aussi à 20 000 pas en
  batch de 12. L'hypothèse est confirmée, sur une seule graine.
- Le rappel perd le plus (−0,059, contre −0,032 pour la précision).
- Le modèle apprend quand même (AP route de 0,62), à la différence des échecs du pilote de Carhaix.
- L'essai ne sépare pas l'effet de la montée de celui de la décroissance : la vague 002 le fait
  ([constat](../findings/cosinus-20000-pas.md)).

[Optimiseur avec montée et cosinus](../techniques/montee-cosinus.md)

[^measurements]: [metrics.json du job 11233](../references/11233.json)
[^control]: [metrics.json du témoin](../references/11207.json)
