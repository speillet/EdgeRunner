---
type: Experiment
title: "Vague 001, essai 1 : LR constant"
description: "Scheduler seul : LR constant à la place de la montée et du cosinus. Essai en cours, sans score."
tags: [scheduler, optimisation, vague-001]
status: draft
generated: {by: anthropic/claude-code, at: "2026-12-22T14:52:21+01:00"}
sources:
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

Essai soumis le 2026-12-22, score à relever. Témoin : graph F1 de 0,8159 à la même graine
[^control], pour un écart-type entre graines de 0,0013
([référence](000-1-reference-a40.md)).

[Optimiseur avec montée et cosinus](../techniques/montee-cosinus.md)

[^control]: [metrics.json du témoin](../references/11207.json)
