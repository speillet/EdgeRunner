# Roadmap autoresearch + LLM Wiki (format OKF)

Dec 15, 2026 · @Stéphane

## État au 2026-12-15

- **Code cible** : SAM-Road++ adapté aux données IGN, dans ce dépôt. **Bloqué** : SAM-Road++ n'a
  pas de licence déclarée ([audit](docs/audit_phase1.md), §1 et §9). Aucun job GPU de la boucle
  ne part avant que ce blocage soit levé.
- **Métrique** : graph F1 à 5 m sur le fold 0 (décidé le 2026-12-15).
- **Vérifié localement avec SAM-Road** : lecture des données IGN, évaluation du fold 0 et rejet
  des modifications aux chemins figés. [Résultats du pilote](#pilote-local-du-2026-12-15).
- **Faisable avant la levée du blocage** : les questions aux administrateurs, `wait_wave.sh`
  et `.claude/settings.json` (phase 0, étapes 1, 2, 6 et 8), ainsi que les pages `Source` du wiki
  (phase 2, étape 3).
- Feuilles de route précédentes : [SAM-Road++ Autoresearch HPC](docs/archive/ROADMAP_SAM-Road++.md)
  (audit de la phase 1, backlog de recherche) et [SAM-Road](docs/archive/ROADMAP_SAM-Road.md)
  (journal des runs). Le code d'entraînement SAM-Road est sur la branche `SAM-Road`.

## Objectif

Cette roadmap ajoute à ce dépôt (extraction du graphe routier sur la BD ORTHO, labels BD TOPO)
une boucle de recherche autonome sur Slurm : Claude Code propose des modifications, les teste en
parallèle sur le cluster, garde celles qui améliorent le graph F1 et consigne ce qu'il apprend
dans un LLM Wiki au format OKF.

| Sujet | Décision |
| --- | --- |
| Boucle | Le principe d'[autoresearch](https://github.com/karpathy/autoresearch), réécrit sous forme de skills Claude Code |
| Code cible | SAM-Road++ adapté aux données IGN dans ce dépôt (EdgeRunner), pas le `train.py` de Karpathy |
| Métrique | graph F1 à 5 m de tolérance, fold 0 de validation, à maximiser |
| Calcul | Slurm, avec `sbatch` dans un premier temps ; submitit en option plus tard |
| Mémoire | [LLM Wiki](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f) au format [OKF](https://okf.md/spec/) v0.3, dans le repo |
| Agent | Claude Code en ligne de commande |

Le critère de réussite : à budget GPU égal, la boucle avec wiki trouve un meilleur graph F1
qu'une recherche manuelle ou qu'une boucle sans mémoire, et ne reteste pas les pistes déjà
écartées.

Le graph F1 est la moyenne harmonique de deux parts : celle du graphe prédit à moins de 5 m de
la BD TOPO, et celle de la BD TOPO à moins de 5 m du graphe prédit (`src/edgerunner/metrics.py`).
La tolérance absorbe le décalage de la BD TOPO, d'environ 2.5 m.

## Ce qui change par rapport à l'autoresearch d'origine

Trois choses changent : les essais partent en parallèle sur le cluster, le budget fixe ne peut
plus être « 5 minutes », et les consignes vivent dans des skills au lieu d'un seul `program.md`.

| Élément | Autoresearch d'origine | Version Slurm + graphe routier |
| --- | --- | --- |
| Fichier modifié | `train.py` seul | Une zone modifiable déclarée : config d'entraînement, modèle, pertes, augmentations |
| Partie figée | `prepare.py` | Folds de validation et de test, labels BD TOPO, script d'évaluation, calcul du graph F1 |
| Métrique | `val_bpb`, à minimiser | graph F1 de validation, à maximiser |
| Budget d'un essai | 5 minutes d'horloge | Nombre de pas fixe, plus un `--time` Slurm en garde-fou |
| Exécution | Un essai à la fois, en local | Une vague de K jobs `sbatch` en parallèle |
| Décision | Garder ou annuler l'essai | Garder le meilleur de la vague s'il dépasse le seuil de bruit |
| Consignes | `program.md` | Skills dans `.claude/skills/`, plus un `program.md` court pour la direction de recherche |
| Mémoire | Historique git et `results.tsv` | Les mêmes, plus le wiki OKF |

Deux points demandent une attention particulière :

- Le budget court est un substitut. Un entraînement complet dure des heures : pour SAM-Road,
  environ 31 min par époque sur 3 A40 et 42 h pour 80 époques. Un essai court ne vaut que s'il
  classe les variantes dans le même ordre que l'entraînement complet. La phase 1 le vérifie.
- Le temps d'attente dans la file Slurm ne compte pas dans le budget. Seul le nombre de pas rend
  les essais comparables.

## Architecture cible

Tout s'ajoute au dépôt existant, sans toucher à son organisation. Les scripts Slurm vont dans
`sbatch/`, le dossier des jobs existant, plutôt que dans un nouveau `slurm/`.

```
EdgeRunner/
├── (existant : src/edgerunner/, configs/, tests/, docs/)
├── CLAUDE.md             # contexte du repo, zone modifiable, zone figée
├── program.md            # direction de recherche, écrite par vous
├── frozen.txt            # liste des chemins figés (évaluation, labels, index des folds)
├── results.tsv           # un essai par ligne : job, commit, état, graph F1
├── .claude/
│   ├── settings.json     # commandes autorisées, écriture refusée sur la zone figée
│   └── skills/
│       ├── autoresearch/ # orchestre une vague d'essais
│       ├── slurm-trial/  # soumet, attend et relève les jobs
│       └── wiki-okf/     # lit, écrit et vérifie le wiki
├── sbatch/
│   ├── (existant : submit.sh, common.sh, stage_data.sh, setup_env.sh, smoke.slurm)
│   ├── trial.slurm       # extrait un commit, entraîne, évalue
│   ├── wait_wave.sh      # bloque jusqu'à la fin de tous les jobs d'une vague
│   └── check_frozen.sh   # refuse un commit qui touche à frozen.txt
├── raw/                  # papiers et notes, en lecture seule
└── wiki/                 # bundle OKF
    ├── index.md
    ├── log.md
    ├── techniques/
    ├── experiments/
    ├── findings/
    └── sources/

$DS/runs/<job_id>/        # sur le store, hors git : copie du code, logs, metrics.json
```

Claude Code tourne sur le nœud de connexion, dans une session `tmux`. Il ne fait qu'éditer,
soumettre et lire des résultats ; tout le calcul GPU part dans les jobs. Aujourd'hui, il tourne
sur un poste de travail et atteint le cluster par ssh : la phase 0 dit s'il peut s'installer sur
le nœud de connexion.

Quatre garde-fous sont assurés par du code, pas par des consignes :

- Isolation : chaque job extrait son commit dans `$DS/runs/<job_id>/src` et s'exécute depuis
  cette copie. Un changement de branche pendant l'attente en file ne modifie pas le code testé.
  Ce garde-fou remplace la copie unique de `submit.sh` (`CODE`), qu'une nouvelle soumission
  écrase pour les jobs encore en attente.
- Zone figée : `settings.json` refuse l'écriture sur les chemins de `frozen.txt`, et
  `check_frozen.sh` rejette avant soumission et avant fusion tout commit qui les touche.
- Score : seul le script d'évaluation figé écrit `metrics.json`, avec le hash du commit et
  celui de la config. L'agent lit ce fichier et ne saisit jamais un graph F1 lui-même.
- Reprise : l'identifiant de chaque job est écrit dans `results.tsv` dès la soumission, avec
  l'état `submitted`. Une session neuve peut reprendre une vague en cours.

## Phase 0 : préparer le repo et le cluster

La phase est terminée quand un job Slurm lancé à la main extrait un commit, entraîne SAM-Road++
sur un budget court et écrit un `metrics.json` contenant le graph F1 et le hash du commit.

Prérequis SAM-Road++, repris de l'audit (§9) :

- licence réglée (demande aux auteurs ou avis juridique) ;
- config d'entraînement reconstruite (clés de SAM-Road et réglages du §5.3 du papier) ;
- `detectron2` et `wandb` neutralisés ;
- coût du rééchantillonnage mesuré sur une A40 ;
- adaptateur d'inférence de SAM-Road++ vers le calcul du score dans `edgerunner.evaluate`.

Étapes :

1. Vérifier avec les administrateurs du cluster : un processus long est-il toléré sur le nœud de
   connexion, et ce nœud a-t-il accès à Internet (Claude Code en a besoin) ?
2. Installer Claude Code sur le nœud de connexion et le lancer dans `tmux`.
3. Lister les chemins figés dans `frozen.txt` :
   - le calcul du graph F1 (`src/edgerunner/metrics.py`) et le script d'évaluation ;
   - les labels (`src/edgerunner/data/{labels,roads}.py`) et les folds
     (`src/edgerunner/data/index.py`, `index/*.parquet`) ;
   - les seuils et la tolérance de l'évaluation.

   Décrire la zone modifiable dans `CLAUDE.md` : modèle, pertes, `data/augment.py`, config
   d'entraînement.
4. Écrire `sbatch/trial.slurm` :
   - il reçoit un hash de commit et une config, et extrait ce commit dans
     `$DS/runs/<job_id>/src` ;
   - il entraîne sur N pas depuis cette copie, puis lance l'évaluation ;
   - il réutilise la copie des données sur le NVMe (`common.sh`) et `run_ddp`.

   Le store refuse `chmod` et `utime`, et git ne peut pas y écrire : pas de `git worktree` sur
   le store. Extraire par `git archive`, sans droits ni dates (à vérifier).
5. Faire écrire `$DS/runs/<job_id>/metrics.json` par le script d'évaluation figé : graph F1
   (précision, rappel), scores secondaires (AP route, AP carrefours, F1 topo), hash du commit,
   hash de la config, graine, nombre de pas.
6. Écrire `sbatch/wait_wave.sh` : il prend une liste d'identifiants de jobs et ne rend la main
   que lorsque tous sont terminés, avec leur état final.
7. Écrire `sbatch/check_frozen.sh` : il compare les fichiers modifiés par un commit à
   `frozen.txt` et échoue s'il y a recoupement.
8. Régler `.claude/settings.json` : autoriser `sbatch`, `squeue`, `sacct`, `scancel`, `git` et
   les trois scripts ; refuser l'écriture sur les chemins figés.
9. Tester à la main : un job normal, puis un commit qui modifie le script d'évaluation, qui doit
   être rejeté.

## Phase 1 : référence et calibrage du budget court

La phase est terminée quand trois valeurs sont fixées : le graph F1 de référence, le seuil de
bruit et le nombre de pas d'un essai.

1. Contrôler l'installation. Si l'usage de Global-Scale est autorisé (audit, §9 point 2),
   reproduire un score publié de SAM-Road++ (audit, §6). Puis lancer un entraînement complet de
   référence : folds 1 à 4 en entraînement, graph F1 sur le fold 0.
2. Choisir un budget court candidat, par exemple 5 à 10 % des pas d'un entraînement complet.
   Pour SAM-Road, cela ferait 2 à 4 h sur 3 A40 ; c'est à recalculer pour SAM-Road++.
3. Mesurer le bruit : lancer la config de référence au budget court avec 3 à 5 graines
   différentes. L'écart-type du graph F1 donne le seuil en dessous duquel un gain ne compte pas.
4. Vérifier le substitut : prendre 3 à 5 variantes dont le classement en entraînement complet
   est connu, les lancer au budget court et comparer l'ordre. Si l'ordre diffère, allonger le
   budget. Aucun classement n'existe encore pour SAM-Road++ : il faut d'abord le mesurer en
   entraînement complet.
5. Noter ces valeurs dans `program.md` et dans `wiki/index.md`, avec le matériel utilisé
   (1 nœud × 3 A40).

Cette phase coûte du GPU mais conditionne tout le reste : une boucle qui optimise un substitut
trompeur produit des gains qui disparaissent en entraînement complet.

### Pilote local du 2026-12-15

Quatre secteurs IGN de 819 m de côté pour l'entraînement et un secteur à Carhaix pour la
validation. Les cinq COG en Lambert-93 viennent du WMS de photographies aériennes IGN, sur une
grille de 20 cm. Les labels sont issus du WFS BD TOPO. Carhaix est à 14,7 km du secteur
d'entraînement le plus proche. Ce découpage de mise au point a été construit localement et son
recouvrement avec les folds officiels reste à vérifier. [WMS Raster IGN](https://cartes.gouv.fr/aide/fr/guides-utilisateur/utiliser-les-services-de-la-geoplateforme/diffusion/wms-raster/) ·
[BD TOPO](https://cartes.gouv.fr/rechercher-une-donnee/dataset/IGNF_BD-TOPO).

Essais avec SAM-Road (`d481854`), une RTX A2000 12 Go, des patches de 256 px à 0,8 m/px,
batch 1 et BF16. À chaque budget court, trois graines (42, 43, 44) pour le témoin et un essai
graine 42 avec couleur et miroir désactivés.

| Jeu | Pas | Essais | Graph F1 à 5 m |
| --- | ---: | ---: | ---: |
| Synthétique, 4 patches de validation | 80 | 4 | 0 |
| IGN, 16 patches de validation | 256 | 4 | 0 |
| IGN, mêmes 16 patches, témoin graine 42 | 1 024 | 1 | 0,564 |

À 256 pas sur IGN, les quatre graphes sont vides aux seuils fixés. À 1 024 pas, le dernier
checkpoint du témoin atteint une précision de 0,857, un rappel de 0,421 et une AP route de 0,412.
Le rapport d'inférence SAM-Road et le calcul sur `main` donnent les mêmes scores du graphe.
Le budget court et le bruit entre graines restent à calibrer sur la référence SAM-Road++.

Les étapes 3 et 7 de la phase 0 sont vérifiées en local. L'étape 5 produit un `metrics.json`
avec la provenance et les métriques sur le pilote. Son exécution sur SLURM reste à valider.

## Phase 2 : créer le wiki au format OKF

La phase est terminée quand `wiki/` est un bundle OKF valide qui contient les leçons des essais
de la phase 1.

### Les règles OKF à respecter

- Un concept = un fichier `.md` avec un en-tête YAML suivi de Markdown.
- Un seul champ est obligatoire : `type`. Sont recommandés : `title`, `description`, `tags`,
  `timestamp`.
- `index.md` et `log.md` sont des noms réservés : le premier liste le contenu d'un dossier, le
  second tient l'historique daté.
- Les pages se lient par des liens Markdown ordinaires, de préférence depuis la racine du
  bundle : `[warmup](/techniques/warmup-lr.md)`.
- Les champs de confiance (depuis la v0.2) disent d'où vient une page et si elle est à jour :
  `sources`, `generated`, `verified`, `status`, `stale_after`.
- Les champs maison se nomment `x-<producteur>-<nom>` (v0.3), ici `x-ar-…`.

### Les types de pages

| Type | Dossier | Contenu |
| --- | --- | --- |
| `Technique` | `techniques/` | Une idée testée : principe, essais, effet sur le graph F1, explication |
| `Experiment` | `experiments/` | Un essai marquant : diff, graph F1, commit git, identifiant du job Slurm |
| `Finding` | `findings/` | Une leçon tirée de plusieurs essais |
| `Source` | `sources/` | Le résumé d'un papier ou d'une note de `raw/` |

### Exemple de page

```markdown
---
type: Technique
title: Perte clDice en complément de la BCE du masque route
description: Ajout d'un terme clDice pondéré à la perte du masque route.
tags: [perte, topologie]
timestamp: 2026-12-15T22:10:00+00:00
x-ar-trials: 3
x-ar-best-delta-graph-f1: 0.6
x-ar-confidence: medium
---

# Effet mesuré
Gain sur 2 graines sur 3 au budget court.
Voir [essai 042](/experiments/042-cldice-0.5.md).

# Pourquoi
Hypothèse : préserve la continuité des routes fines et sous couvert végétal.

# À tester ensuite
Confirmer en entraînement complet.
```

Les champs `x-ar-…` sont le cœur de l'adaptation : ils obligent l'agent à dire sur combien
d'essais repose une conclusion. Les valeurs de l'exemple sont fictives. La syntaxe exacte de
`generated` et `verified` est à reprendre du
[SPEC.md officiel](https://github.com/GoogleCloudPlatform/knowledge-catalog/tree/main/okf).

### Étapes

1. Créer `wiki/index.md` avec `okf_version: "0.3"`, un titre, une description, le matériel et
   les valeurs de la phase 1, puis un `index.md` par sous-dossier.
2. Premier chargement : faire écrire à Claude Code les pages `Technique` et `Finding` issues des
   essais de la phase 1.
3. Déposer dans `raw/` les papiers de référence : SAM-Road, SAM-Road++, Segment Anything,
   Sat2Graph et quelques papiers récents d'extraction de routes. Faire ensuite créer les pages
   `Source`. Le hook pre-commit refuse les fichiers de plus de 1.5 Mo : garder les gros PDF hors
   de git et n'en versionner que la note.
4. Valider le bundle, à la main ou avec un outil comme [okflib](https://pypi.org/project/okflib/).

## Phase 3 : écrire les skills

La phase est terminée quand la commande `/autoresearch` déroule une vague complète de bout en
bout sans intervention.

Une skill Claude Code est un dossier `.claude/skills/<nom>/` qui contient un `SKILL.md` : un
en-tête YAML avec une description, puis les instructions. Le corps ne se charge que lorsque la
skill sert, et le dossier peut contenir des scripts.

| Skill | Rôle | S'appuie sur |
| --- | --- | --- |
| `autoresearch` | Dérouler une vague : reprendre, lire, proposer, soumettre, décider, consigner | Les deux autres skills |
| `slurm-trial` | Soumettre un essai par commit, attendre la vague, relever `metrics.json`, classer les échecs | `trial.slurm`, `wait_wave.sh`, `check_frozen.sh` |
| `wiki-okf` | Règles OKF, gabarits de pages, lecture avant essai, écriture après, lint | Gabarits de pages |

Le déroulé d'une vague, tel que l'écrit la skill `autoresearch` :

```markdown
---
name: autoresearch
description: Déroule une vague d'essais de recherche autonome sur Slurm. À utiliser quand on demande de lancer ou de continuer la boucle autoresearch.
---

0. Reprise : si results.tsv contient des essais en état submitted,
   ne propose rien de nouveau et reprends à l'étape 5 avec ces jobs.
1. Lis program.md, puis wiki/index.md et les pages liées (skill wiki-okf).
2. Propose K-1 hypothèses distinctes, une phrase chacune. Écarte celles
   dont la technique est en status: deprecated sans raison nouvelle.
   Le K-ième essai est le témoin : la base, sans aucun changement.
3. Pour chaque hypothèse : crée une branche ar/<vague>-<k> depuis la
   branche de recherche, applique le changement, puis commite.
   Lance sbatch/check_frozen.sh sur le commit ; s'il échoue, abandonne
   l'hypothèse et note-le.
4. Soumets chaque essai par son hash de commit (skill slurm-trial).
   Écris aussitôt une ligne par job dans results.tsv, état submitted.
5. Attends la fin de la vague par un seul appel à sbatch/wait_wave.sh.
   N'interroge pas squeue en boucle.
6. Relève le graph F1 uniquement dans $DS/runs/<job_id>/metrics.json,
   après avoir vérifié que le hash de commit du fichier est celui soumis.
7. Contrôle le témoin : s'il s'écarte du graph F1 de référence de plus
   que le seuil de bruit, la vague est invalide. Ne fusionne rien,
   signale-le dans wiki/log.md et arrête.
8. Sinon, fusionne le meilleur essai s'il dépasse le témoin de plus que
   le seuil de bruit, après un nouveau passage de check_frozen.sh.
   Les autres essais positifs deviennent des candidats à retester
   sur la nouvelle base.
9. Mets à jour results.tsv (état final et graph F1, échecs compris), puis
   le wiki (skill wiki-okf), puis commite.
```

Comme tout l'état vit dans git, `results.tsv` et le wiki, chaque vague peut démarrer dans une
session neuve, y compris après une interruption en cours de vague. Deux façons de lancer :

- en interactif, dans `tmux` : `claude`, puis `/autoresearch` ;
- en script, une vague par appel : `claude -p "Lance une vague autoresearch"`, avec
  `--allowedTools` pour les commandes autorisées, `--permission-mode dontAsk` et `--max-turns`.

À vérifier sur votre version de Claude Code : la syntaxe du champ `allowed-tools` d'une skill et
celle des règles de `settings.json`, dans la
[documentation des skills](https://code.claude.com/docs/en/skills) et
[des permissions](https://code.claude.com/docs/en/permissions).

## Phase 4 : faire tourner la boucle sur Slurm

La phase est terminée quand un gain trouvé au budget court se confirme en entraînement complet.

1. Démarrer petit : des vagues de 2 à 4 essais, relues une par une, pour corriger les skills.
2. Passer en autonome : enchaîner les vagues la nuit, avec un plafond de jobs simultanés et un
   plafond d'heures GPU par nuit écrits dans `program.md`.
3. Tous les 3 à 5 vagues, faire une passe de lint du wiki :
   - trancher les pages qui se contredisent par un nouvel essai ;
   - retester avec d'autres graines les conclusions en confiance `low` ;
   - passer en `status: deprecated` les pistes abandonnées, avec `superseded_by` ;
   - signaler les liens cassés et les pages orphelines.
4. Chaque matin : lire `wiki/log.md`, valider les `Finding` solides (champ `verified`), ajuster
   `program.md`.
5. Chaque semaine : relancer en entraînement complet la meilleure branche et comparer au score
   de référence.

Les états de job à traiter explicitement dans `slurm-trial` : `FAILED`, `TIMEOUT`,
`OUT_OF_MEMORY`, `CANCELLED` et `PREEMPTED`. Un essai échoué n'est pas un graph F1 nul : il va
dans `results.tsv` avec son état, et dans le wiki s'il apprend quelque chose (par exemple une
variante qui dépasse la mémoire GPU).

Chaque vague réserve un job au témoin, c'est-à-dire la base sans changement. Il coûte une place
GPU par vague, mais il sert de point de comparaison mesuré dans les mêmes conditions et révèle
une dérive du cluster (pilotes, nœuds différents, données déplacées).

## Phase 5 (plus tard) : submitit et montée en puissance

Cette phase ne démarre que si la gestion des jobs par scripts devient le point faible.

- Remplacer `trial.slurm` et le suivi par `squeue` par
  [submitit](https://github.com/facebookincubator/submitit) : soumission et récupération des
  résultats depuis Python, tableaux de jobs, reprise après préemption.
- Seule la skill `slurm-trial` change ; `autoresearch` et `wiki-okf` restent identiques.
- Faire tourner plusieurs agents sur des axes de recherche différents, avec le même wiki.
- Ajouter un second palier de budget : les meilleurs essais courts passent en essai moyen avant
  l'entraînement complet.

## Risques

Le risque principal est d'optimiser le budget court au lieu du vrai score : des gains qui
disparaissent en entraînement complet.

| Risque | Parade |
| --- | --- |
| SAM-Road++ inutilisable faute de licence | Rien ne tourne avant la levée du blocage (audit, §9) ; les étapes sans GPU avancent en attendant |
| Le budget court classe mal les variantes | Calibrage de la phase 1, confirmation hebdomadaire en entraînement complet |
| Fausse leçon tirée d'un essai bruité | Seuil de bruit, témoin dans chaque vague, champs `x-ar-trials` et `x-ar-confidence` |
| Job exécuté avec le mauvais code | Extraction du commit dans `$DS/runs/<job_id>/src`, hash vérifié dans `metrics.json` |
| L'agent modifie l'évaluation ou les labels pour gagner | Écriture refusée dans `settings.json`, `check_frozen.sh` avant soumission et avant fusion |
| Gain obtenu en changeant les seuils d'inférence | Seuils et tolérance de l'évaluation dans la zone figée |
| Score recopié ou inventé | `metrics.json` écrit par le seul script d'évaluation |
| Session interrompue en cours de vague | État `submitted` dans `results.tsv`, étape de reprise de la skill |
| Dérive du cluster entre deux vagues | Témoin comparé au graph F1 de référence, vague invalidée en cas d'écart |
| Surapprentissage du fold 0 à force d'essais | Folds `test` et `ext_test` jamais vus par la boucle, pour le bilan final |
| Consommation GPU ou de tokens incontrôlée | Plafonds dans `program.md`, `--time` sur chaque job, attente par `wait_wave.sh` |
| Changements parallèles incompatibles entre eux | Une seule fusion par vague, les autres idées repartent de la nouvelle base |
| Wiki trop gros pour le contexte | Lecture par `index.md` d'abord, pages courtes |
| Règles du cluster (processus long, accès réseau) | Validation avec les administrateurs en phase 0 |

## Questions ouvertes

- [x] Quel repo, quel jeu de données et quel modèle de référence ? Ce dépôt (EdgeRunner).
  Données : BD ORTHO 0.20 m et labels BD TOPO, avec les folds de road_graph_extractor
  (entraînement 1 à 4, validation 0, `test`, `ext_test`). Modèle : SAM-Road++, sans référence
  IGN à ce jour.
- [ ] La licence de SAM-Road++ est-elle obtenue ? Point bloquant (audit, §9 point 1).
- [ ] L'usage de Global-Scale est-il autorisé, pour contrôler l'installation sur un score publié ?
- [ ] Combien de GPU en parallèle et quel plafond d'heures GPU par nuit ? Un job utilise
  aujourd'hui 1 nœud × 3 A40, sur les partitions `jz` et `jz-nvme`, partagées avec d'autres
  équipes.
- [ ] Le nœud de connexion accepte-t-il un processus long avec accès à Internet ?
- [ ] Durée d'un entraînement complet, pour dimensionner le budget court ? Pour SAM-Road :
  environ 31 min par époque, et 80 époques en 42 h. Pour SAM-Road++, c'est à mesurer, car le
  rééchantillonnage passe par une boucle Python.
- [x] Existe-t-il un jeu de test séparé du jeu de validation ? Oui : le fold `test` (20 dalles,
  jamais utilisé) et `ext_test` (69 dalles de 14 départements hors Bretagne).

## Sources

- [karpathy/autoresearch](https://github.com/karpathy/autoresearch), dernier commit du 26 mars 2026
- [LLM Wiki, gist de Karpathy](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f), avril 2026
- [Introducing the Open Knowledge Format](https://cloud.google.com/blog/products/data-analytics/how-the-open-knowledge-format-can-improve-data-sharing), Google Cloud, 12 juin 2026
- [Guide annoté de la spec OKF](https://okf.md/spec/), version 0.3 du 18 novembre 2026
- [Skills Claude Code](https://code.claude.com/docs/en/skills) et [exécution en ligne de commande](https://code.claude.com/docs/en/headless), documentation officielle
- [Audit de SAM-Road++](docs/audit_phase1.md) (2026-12-15) et
  [arXiv 2411.16733](https://arxiv.org/abs/2411.16733)

Les parties Slurm et submitit reposent sur des connaissances générales, sans source consultée
pour ce document.
