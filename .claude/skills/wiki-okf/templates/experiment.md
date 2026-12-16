---
type: Experiment
title: "Vague <NNN>, essai <k> : <changement testé>"
description: "<Une phrase : le changement testé et son effet sur le graph F1.>"
tags: [<technique>, vague-<NNN>]
generated: {by: anthropic/claude-code, at: "<date -Iseconds>"}
sources:
  - id: measurements
    title: "metrics.json du job <job_id>"
    resource: ../references/<job_id>.json
  - id: control
    title: "metrics.json du témoin, job <job_id_témoin>"
    resource: ../references/<job_id_témoin>.json
x-ar-trials: 1
x-ar-job: "<job_id>"
x-ar-commit: <hash complet du commit soumis>
---

# Changement

<Ce que l'essai change par rapport à la base, en une ou deux phrases. Branche ar/<NNN>-<k>,
budget de <N> pas, graine <s>.>

# Résultat

| Essai | Job | Graph F1 à 5 m | Précision | Rappel |
| --- | --- | ---: | ---: | ---: |
| Témoin | <job_id_témoin> | <graph_f1> | <graph_precision> | <graph_recall> |
| <Variante> | <job_id> | <graph_f1> | <graph_precision> | <graph_recall> |

Écart au témoin : <graph_f1 essai − graph_f1 témoin>, pour un seuil de bruit de <seuil>.
[^measurements] [^control]

<Pour un échec : l'état Slurm (OUT_OF_MEMORY, TIMEOUT…) et sa cause à la place du tableau.>

# Lecture

<Ce que l'essai apprend, et ce qui reste à tester.>
[<Technique>](../techniques/<slug>.md)

[^measurements]: [metrics.json du job <job_id>](../references/<job_id>.json)
[^control]: [metrics.json du témoin](../references/<job_id_témoin>.json)
