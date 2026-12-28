---
name: wiki-okf
description: Lit et tient à jour le wiki OKF de la boucle autoresearch (wiki/). À utiliser avant de proposer les essais d'une vague, après la collecte d'une vague pour consigner essais, techniques et constats, pour ajouter une fiche de lecture depuis raw/, et pour la passe de lint du wiki.
---

# Wiki OKF de la boucle

`wiki/` garde ce que la boucle a appris d'une vague à l'autre. C'est un bundle
[OKF v0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md) :
une page par concept, courte, en français, avec un en-tête YAML. Les gabarits sont dans
`templates/`, à copier puis compléter.

| Type | Dossier | Quand l'écrire |
| --- | --- | --- |
| `Experiment` | `experiments/` | Meilleur essai d'une vague, essai qui s'écarte du témoin de plus que le seuil de bruit, échec instructif |
| `Technique` | `techniques/` | Dès le premier essai d'une idée, puis à chaque nouvel essai |
| `Finding` | `findings/` | Quand plusieurs essais montrent le même effet |
| `Source` | `sources/` | Pour un papier ou une note de `raw/` |

`references/` garde les mesures citées par les pages : une copie de chaque `metrics.json` utilisé.

## Lire avant de proposer

1. Lire `wiki/index.md`, puis `techniques/index.md` et `findings/index.md`.
2. N'ouvrir que les pages proches des hypothèses envisagées. Suivre leurs liens vers les
   expériences quand un chiffre compte.
3. Écarter une hypothèse dont la technique est en `status: deprecated`, sauf raison nouvelle
   écrite dans l'hypothèse. Suivre `superseded_by` vers la technique qui la remplace.
4. Prendre un constat en `x-ar-confidence: low` pour une piste, pas pour un acquis.
5. Lire les entrées de `log.md` depuis la dernière vague de confirmation : un candidat qui y est
   noté « à confirmer à la graine 43 » passe avant toute nouvelle hypothèse (skill
   autoresearch, étape 2).

## Écrire après une vague

Après `trial_results.py collect`, dans cet ordre :

1. Mesures : copier tel quel `metrics.json` dans `wiki/references/<job_id>.json` pour chaque essai
   cité, témoin compris, et l'ajouter à `references/index.md`. Ne jamais saisir un score à la
   main : les chiffres des pages se lisent dans ces copies, citées dans `sources`.
2. Expériences : une page `experiments/<NNN>-<k>-<slug>.md` par essai marquant, avec la vague sur
   trois chiffres (`007-2-cldice.md`). Elle donne la branche `ar/<NNN>-<k>`, le commit, le job, le
   graph F1 et l'écart au témoin. Un échec (`FAILED`, `TIMEOUT`, `OUT_OF_MEMORY`…) a sa page s'il
   apprend quelque chose, avec l'état Slurm à la place du score. Le témoin n'a pas de page : les
   pages de sa vague citent ses mesures.
3. Techniques : créer ou mettre à jour la page. `x-ar-trials` compte tous les essais de la
   technique. `x-ar-best-delta-graph-f1` garde le meilleur écart au témoin de la même vague, à
   l'échelle de `graph_f1` : 0.006 pour un gain de 0,6 point.
4. Constats : écrire ou réviser un `Finding` quand un effet se répète. Corriger un constat
   qu'un nouvel essai contredit, sans le laisser en l'état.
5. Index et journal : ajouter chaque nouvelle page à l'`index.md` de son dossier
   (`- [Titre](fichier.md)`). Puis ajouter en tête de `log.md`, sous `## AAAA-MM-JJ` (date la
   plus récente en premier), une ligne par vague : essais, meilleur écart au témoin, décision.
   La décision nomme les candidats à confirmer à la graine 43, ou l'issue de leur confirmation.
   Une vague invalide (témoin hors du seuil de bruit) n'a qu'une ligne de journal.
6. Contrôler (section suivante), puis commiter le wiki avec `results.tsv`.

Confiance (`x-ar-confidence`) :

- `low` : un seul essai, une seule graine, ou un écart sous le seuil de bruit de `program.md` ;
- `medium` : effet de même signe, au-delà du seuil, aux graines 42 et 43 : un gain confirmé ;
- `high` : effet de même signe, au-delà du seuil, sur au moins trois graines (par exemple la
  mesure hebdomadaire de la branche de recherche, feuille de route, phase 4, étape 5).

Règles d'écriture :

- `generated: {by: anthropic/claude-code, at: "<date -Iseconds>"}` sur chaque page créée ou
  modifiée sur le fond. Garder les champs inconnus d'une page modifiée.
- Mettre entre guillemets les `title` et `description`, y compris ceux de `sources` : avec
  l'espace française avant les deux-points (« essai 2 : perte »), une valeur YAML sans
  guillemets devient illisible.
- Ne jamais écrire `verified` : ce champ porte la relecture humaine.
- Liens relatifs au fichier (`../experiments/007-2-cldice.md`), pour qu'ils marchent dans
  GitHub. Chaque note `[^id]` renvoie à une entrée de `sources` de même `id`.
- Abandonner une piste : `status: deprecated`, plus `superseded_by` (chemin relatif) si une
  autre technique la remplace. Garder la page.

## Ajouter une fiche de lecture

Déposer le PDF dans `raw/papers/` (hors de git), ajouter sa ligne à `raw/index.md`, écrire la
page depuis `templates/source.md` et l'ajouter à `sources/index.md`. Citer la version arXiv lue.

## Contrôler

```bash
python .claude/skills/wiki-okf/scripts/check_wiki.py wiki
```

`python` est celui de l'env conda, avec lequel Claude Code est lancé (skill slurm-trial) : le
script ne demande que PyYAML, et la règle d'autorisation de `.claude/settings.json` porte sur
cette forme. En local, hors de l'env conda : `uv run python` au lieu de `python`. Le script
vérifie les règles ci-dessus : types et dossiers, champs `x-ar-*`, mesures citées, notes, liens,
index et journal. Corriger chaque erreur avant de commiter. Le validateur de référence OKF
(`validate.py wiki --strict`) complète ce contrôle pendant la passe de lint, s'il est installé.

## Passe de lint, toutes les 3 à 5 vagues

1. Lancer le contrôle.
2. Chercher les pages qui se contredisent et proposer à la vague suivante l'essai qui tranche.
3. Lister les constats `low` à retester avec d'autres graines.
4. Passer en `deprecated` les pistes abandonnées.
5. Noter la passe dans `log.md`.
