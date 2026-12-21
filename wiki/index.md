---
okf_version: "0.3"
title: EdgeRunner
description: Sources et résultats des essais d'extraction de graphes routiers sur les orthophotos IGN.
---

# EdgeRunner

- [Sources](sources/index.md) et protocoles publiés.
- [Expériences](experiments/index.md) avec leur provenance.
- [Constats](findings/index.md) tirés des scores mesurés.
- [Techniques](techniques/index.md) testées.
- [Références de mesure](references/index.md).
- [Journal](log.md).

La boucle vise le graph F1 à 5 m sur le fold 0 des données IGN. La référence SAM-Road++ et le
budget d'essai restent à établir sur les A40 du cluster. Le pilote SAM-Road sur RTX A2000 fournit
une première mesure de variabilité. [Pilote de Carhaix](experiments/pilote-carhaix.md) Le pilote
SAM-Road++ montre qu'au budget court, l'optimiseur de l'article laisse la plupart des graphes vides.
[Pilote SAM-Road++](experiments/pilote-samroadpp.md)
