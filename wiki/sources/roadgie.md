---
type: Source
title: RoadGIE
description: Segmentation interactive des routes avec prompts qui décrivent leur connectivité.
tags: [roadgie, segmentation, connectivite]
generated: {by: openai/codex, at: "2026-12-16T00:28:05+01:00"}
sources:
  - id: paper
    title: RoadGIE A Global-Scale Aerial Benchmark for Generalizable Interactive Road Extraction
    resource: https://arxiv.org/abs/2605.26862v1
---

# Méthode

RoadGIE utilise des clics et des tracés liés à la structure des routes pour guider
les corrections interactives. Le papier adapte une perte de rappel du squelette
aux interactions successives et introduit le jeu WorldRoadSeg-360K pour mesurer la
généralisation de la segmentation aérienne. [^paper]

# Usage dans EdgeRunner

La perte de rappel du squelette donne une piste pour renforcer la continuité des
masques. Une comparaison directe avec RoadGIE demanderait un protocole commun
pour les prompts et les métriques.

[^paper]: [Article de Peng et al.](https://arxiv.org/abs/2605.26862v1)
