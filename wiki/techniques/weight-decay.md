---
type: Technique
title: "Weight decay"
description: "Régularisation découplée d'AdamW, réglée par optim.weight_decay ; à 0, l'optimiseur est Adam."
tags: [optimisation, regularisation]
generated: {by: anthropic/claude-code, at: "2026-12-23T10:36:26+01:00"}
sources:
  - id: measurements
    title: "metrics.json du job 11234"
    resource: ../references/11234.json
  - id: control
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
x-ar-trials: 1
x-ar-best-delta-graph-f1: 0.0011
x-ar-confidence: low
---

# Principe

`optim.weight_decay` vaut 0,05 dans la config de référence. Il ne s'applique ni aux biais, ni aux normes,
ni aux embeddings de position. À 0, AdamW se réduit à Adam.

# Essais

- [Vague 001, essai 2](../experiments/001-2-adam-sans-decay.md) : 0 au lieu de 0,05, +0,0011.

# Effet mesuré

Aucun effet mesurable à 20 000 pas, graine 42 : 0,8170 sans weight decay contre 0,8159 avec 0,05. L'écart reste
sous l'écart-type entre graines (0,0012). [^measurements] [^control]

Le pilote de Carhaix changeait le weight decay en même temps que le planning du
LR : il ne dit rien de son effet propre.

# À tester ensuite

Un weight decay de 0,1, la valeur du code de SAM-Road.

[^measurements]: [metrics.json du job 11234](../references/11234.json)
[^control]: [metrics.json du témoin](../references/11207.json)
