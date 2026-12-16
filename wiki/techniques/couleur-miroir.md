---
type: Technique
title: Augmentation de couleur et miroir
description: Ablation des changements de couleur et de la symétrie horizontale pendant l'entraînement.
tags: [augmentation, ablation, pilote]
generated: {by: openai/codex, at: "2026-12-16T00:28:05+01:00"}
sources:
  - id: measurements
    title: Essais IGN à 256 pas
    resource: ../references/pilote-carhaix.json
x-ar-trials: 2
x-ar-confidence: low
---

# Réglage

La variante désactive `augment.color` et `data.flip`. Les rotations par quarts
de tour restent actives. Les deux entraînements comparés utilisent la graine 42
et la même validation. [^measurements]

# Résultat

Les deux graphes sont vides après 256 pas. L'effet des augmentations reste à
mesurer à un budget où le témoin produit des arêtes. [Pilote de Carhaix](../experiments/pilote-carhaix.md)

[^measurements]: [Mesures du pilote](../references/pilote-carhaix.json)
