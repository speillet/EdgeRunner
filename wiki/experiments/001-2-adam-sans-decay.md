---
type: Experiment
title: "Vague 001, essai 2 : Adam sans weight decay"
description: "Optimiseur seul : weight decay de 0, soit Adam à la place d'AdamW. Essai en cours, sans score."
tags: [weight-decay, optimisation, vague-001]
status: draft
generated: {by: anthropic/claude-code, at: "2026-12-22T14:52:21+01:00"}
sources:
  - id: control
    title: "metrics.json du témoin, job 11207"
    resource: ../references/11207.json
x-ar-trials: 1
x-ar-job: "11234"
x-ar-commit: 0bc9936807ed7bddd16b1a6fe5fea4d7152d16b0
---

# Changement

Optimiseur seul. Avec un weight decay nul, AdamW se réduit à Adam, l'optimiseur de l'article. La montée et
le cosinus sont conservés.

| Clé de `configs/train.yaml` | Témoin (11207) | Essai (11234) |
| --- | ---: | ---: |
| `optim.weight_decay` | 0,05 | **0,0** |

Tout le reste est identique au témoin : commit `0bc9936`, graine 42, 20 000 pas, données, modèle, pertes et
augmentations. Le changement est dans la config de l'archive `$DS/trials/ar-001-optim/adam-sans-decay-s42`, sans
branche `ar/` ni modification de code. Empreinte de la config : `98067122f70ca08da22da10d6e01c29780833f3db821a2760a988ca0dd178806`.

# Hypothèse

Si le graph F1 ne bouge pas, le weight decay de 0,05 ne contribue pas au gain de la recette actuelle.

# Résultat

Essai soumis le 2026-12-22, score à relever. Témoin : graph F1 de 0,8159 à la même graine
[^control], pour un écart-type entre graines de 0,0013
([référence](000-1-reference-a40.md)).

[Weight decay](../techniques/weight-decay.md)

[^control]: [metrics.json du témoin](../references/11207.json)
