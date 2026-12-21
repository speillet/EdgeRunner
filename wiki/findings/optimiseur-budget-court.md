---
type: Finding
title: "Au budget court, l'optimiseur de l'article laisse la plupart des graphes vides"
description: "Sur le pilote de Carhaix à 1 024 pas, Adam à LR constant ne produit un graphe que pour une graine sur cinq ; la montée et le cosinus en sauvent trois sur cinq."
tags: [optimisation, budget, bruit, samroadpp]
generated: {by: anthropic/claude-code, at: "2026-12-21T14:04:19+01:00"}
sources:
  - id: measurements
    title: "metrics.json des seize essais du pilote SAM-Road++"
    resource: ../references/pilote-samroadpp.json
x-ar-trials: 10
x-ar-confidence: medium
---

# Constat

À 1 024 pas en batch 1, SAM-Road++ avec l'optimiseur de l'article ne produit un graphe que pour
une graine sur cinq. Il s'agit d'Adam à LR constant, sans montée, la config d'alors. Le graph F1
moyen est de 0,072. Avec une montée sur 3 % des pas puis un cosinus (AdamW, weight decay 0,05),
trois graines sur cinq produisent un graphe, et la moyenne monte à 0,403. [^measurements]

La plupart des essais qui échouent, cinq sur sept, gardent une AP route entre 0,10 et 0,15 : le
masque de route n'a pas appris, et le graphe est vide au seuil de 0,5. Même avec la montée, deux
graines sur cinq échouent : à ce budget, la dispersion entre graines domine.

# Base

- [Pilote SAM-Road++ sur Carhaix](../experiments/pilote-samroadpp.md) : graines 42 à 46,
  1 024 pas, 16 patches de 256 px à 0,8 m, RTX A2000.

# Portée

Le constat vaut pour un batch de 1 et 1 024 pas. Sur le cluster, avec un batch de 12, un LR
constant peut se comporter autrement. La base utilise la montée et le cosinus depuis le
2026-12-21 : la phase 1 doit vérifier ce choix au budget court des A40, contre l'optimiseur de
l'article, sur au moins trois graines. Elle doit
aussi compter les essais dont l'AP route reste sous 0,15 : un tel essai mesure un échec
d'apprentissage, pas l'effet d'une variante.

[^measurements]: [Mesures et réglages des seize essais](../references/pilote-samroadpp.json)
