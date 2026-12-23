---
type: Experiment
title: "Vague 001, essai 2 : Adam sans weight decay"
description: "Optimiseur seul : weight decay de 0, soit Adam à la place d'AdamW. L'écart de 0,001 reste sous le bruit."
tags: [weight-decay, optimisation, vague-001]
generated: {by: anthropic/claude-code, at: "2026-12-23T10:36:26+01:00"}
sources:
  - id: measurements
    title: "metrics.json du job 11234"
    resource: ../references/11234.json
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

| Essai | Job | Graph F1 à 5 m | Précision | Rappel | AP route |
| --- | --- | ---: | ---: | ---: | ---: |
| Témoin | 11207 | 0,8159 | 0,9242 | 0,7303 | 0,6816 |
| Adam sans weight decay | 11234 | 0,8170 | 0,9212 | 0,7340 | 0,6799 |

Écart au témoin : +0,0011, pour un écart-type entre graines de 0,0012
([référence](000-1-reference-a40.md)). [^measurements] [^control]

# Lecture

- L'écart reste sous le bruit : aucun effet mesurable du weight decay de 0,05 à la graine 42. L'essai ne
  montre ni gain ni perte à le retirer.
- Avec l'[essai 1](001-1-lr-constant.md), le gain de la recette actuelle vient du planning du LR plutôt que
  du weight decay.

[Weight decay](../techniques/weight-decay.md)

[^measurements]: [metrics.json du job 11234](../references/11234.json)
[^control]: [metrics.json du témoin](../references/11207.json)
