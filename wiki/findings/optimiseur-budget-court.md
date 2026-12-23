---
type: Finding
title: "Au budget court, l'optimiseur de l'article laisse la plupart des graphes vides"
description: "Sur le pilote de Carhaix à 1 024 pas, Adam à LR constant ne produit un graphe que pour une graine sur cinq ; la montée et le cosinus en sauvent trois sur cinq."
tags: [optimisation, budget, bruit, samroadpp]
generated: {by: anthropic/claude-code, at: "2026-12-23T10:36:26+01:00"}
sources:
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: m11233
    title: "metrics.json du job 11233"
    resource: ../references/11233.json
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

Les graphes vides sont propres au batch de 1 et à 1 024 pas. Sur les A40, à 20 000 pas en batch de 12, le LR
constant apprend (AP route de 0,62) mais reste derrière : graph F1 de 0,7665 contre 0,8159 avec la montée et
le cosinus, à la graine 42. [^m11233] [^m11207]
[Vague 001, essai 1](../experiments/001-1-lr-constant.md)

La base garde donc la montée et le cosinus. Le budget court des A40 n'a pas été testé. Il faudra y
compter les essais dont l'AP route reste sous 0,15 : un tel essai mesure un échec
d'apprentissage, pas l'effet d'une variante.

[^m11207]: [metrics.json du job 11207](../references/11207.json)
[^m11233]: [metrics.json du job 11233](../references/11233.json)
[^measurements]: [Mesures et réglages des seize essais](../references/pilote-samroadpp.json)
