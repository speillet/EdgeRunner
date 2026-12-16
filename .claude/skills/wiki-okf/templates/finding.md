---
type: Finding
title: "<Le constat, en une phrase courte>"
description: "<Une phrase : ce qui est établi et sur quels essais.>"
tags: [<thème>]
generated: {by: anthropic/claude-code, at: "<date -Iseconds>"}
sources:
  - id: measurements
    title: "metrics.json des jobs <job_id>, <job_id>"
    resource: ../references/<job_id>.json
x-ar-trials: <nombre d'essais qui l'étayent>
x-ar-confidence: <low | medium | high>
---

# Constat

<L'effet observé, chiffré. [^measurements]>

# Base

- [Vague <NNN>, essai <k>](../experiments/<NNN>-<k>-<slug>.md)
- <Graines, budget, seuil de bruit.>

# Portée

<Ce que le constat ne dit pas : autre budget, autre fold, entraînement complet.>

[^measurements]: [metrics.json du job <job_id>](../references/<job_id>.json)
