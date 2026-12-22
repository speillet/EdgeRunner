---
type: Technique
title: "Weight decay"
description: "Régularisation découplée d'AdamW, réglée par optim.weight_decay ; à 0, l'optimiseur est Adam."
tags: [optimisation, regularisation]
generated: {by: anthropic/claude-code, at: "2026-12-22T14:52:21+01:00"}
x-ar-trials: 1
x-ar-confidence: low
---

# Principe

`optim.weight_decay` vaut 0,05 dans la config de référence. Il ne s'applique ni aux biais, ni aux normes,
ni aux embeddings de position. À 0, AdamW se réduit à Adam.

# Essais

- [Vague 001, essai 2](../experiments/001-2-adam-sans-decay.md) : 0 au lieu de 0,05, en cours.

# Effet mesuré

Aucun score pour l'instant. Le pilote de Carhaix changeait le weight decay en même temps que le planning du
LR : il ne dit rien de son effet propre.

# À tester ensuite

Un weight decay de 0,1, la valeur du code de SAM-Road.
