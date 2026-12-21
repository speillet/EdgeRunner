---
type: Technique
title: "Apports de SAM-Road++ : déplacement des nœuds et ligne prolongée"
description: "Les deux ajouts de SAM-Road++ à SAM-Road, activés ou non ensemble ; aucun gain mesuré à 1 024 pas sur le pilote."
tags: [architecture, samroadpp, topologie]
generated: {by: anthropic/claude-code, at: "2026-12-21T13:17:23+01:00"}
sources:
  - id: measurements
    title: "metrics.json des seize essais du pilote SAM-Road++"
    resource: ../references/pilote-samroadpp.json
x-ar-trials: 12
x-ar-confidence: low
---

# Principe

`model.NODE_RESAMPLING` déplace, à l'entraînement seulement, chaque nœud cible vers le maximum
du masque prédit, dans un rayon de 8 m. `model.EXTENDED_LINE` échantillonne le masque de route
le long de la paire et sur 8 m au-delà de chaque nœud, en entrée du TopoNet. Les deux sont
activés par défaut dans `configs/train.yaml`.

# Essais

- [Pilote SAM-Road++ sur Carhaix](../experiments/pilote-samroadpp.md) : avec la montée et le
  cosinus, 0,403 de graph F1 moyen avec les apports contre 0,458 sans, sur cinq graines.

# Effet mesuré

Aucun gain à ce budget. Les moyennes diffèrent de −0,055, bien en deçà de la dispersion entre
graines (écarts-types de 0,38 et 0,20). Avec les apports, deux graines sur cinq laissent le
masque de route sans apprentissage, contre aucune sans eux. [^measurements]

# À tester ensuite

- Le même contraste au budget court du cluster, sur les folds officiels.
- Activer le déplacement des nœuds après la montée du LR seulement. Au début de
  l'entraînement, le masque prédit est encore du bruit : y déplacer les nœuds cibles fausse la
  perte de topologie, ce qui pourrait expliquer les échecs.

[^measurements]: [Mesures et réglages des seize essais](../references/pilote-samroadpp.json)
