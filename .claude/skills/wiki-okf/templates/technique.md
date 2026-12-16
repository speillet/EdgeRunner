---
type: Technique
title: "<Nom de la technique>"
description: "<Une phrase : le principe de la modification.>"
tags: [<famille, par exemple perte, augmentation, architecture, optimisation, données>]
generated: {by: anthropic/claude-code, at: "<date -Iseconds>"}
sources:
  - id: measurements
    title: "metrics.json du job <job_id>"
    resource: ../references/<job_id>.json
x-ar-trials: <nombre d'essais de la technique, toutes vagues>
x-ar-best-delta-graph-f1: <meilleur écart au témoin de la même vague, échelle de graph_f1>
x-ar-confidence: low
---

# Principe

<Ce qui change dans le modèle, les pertes, les augmentations ou la configuration.>

# Essais

- [Vague <NNN>, essai <k>](../experiments/<NNN>-<k>-<slug>.md) : <écart au témoin>.

# Effet mesuré

<Signe et taille de l'effet, comparés au seuil de bruit. [^measurements]>

# À tester ensuite

<Autre graine, autre réglage, ou entraînement complet.>

[^measurements]: [metrics.json du job <job_id>](../references/<job_id>.json)
