# Roadmap autoresearch + LLM Wiki (format OKF)

Dec 15, 2026 · @Stéphane

## État au 2026-12-24

- **Code cible** : SAM-Road++ adapté aux données IGN, dans ce dépôt. Le code des auteurs n'a pas
  de licence déclarée ([audit](docs/audit_phase1.md), §1 et §9). `src/edgerunner/models/` réécrit
  le modèle d'après le papier, sur la base de SAM-Road (MIT), sans reprendre leur code. Le
  2026-12-21, le mainteneur a jugé cette réécriture suffisante : la licence ne bloque plus les
  jobs GPU. Aucun code du dépôt des auteurs ne doit entrer dans ce dépôt.
- **Métrique** : graph F1 à 5 m sur le fold 0 (décidé le 2026-12-15).
- **Protocole corrigé le 2026-12-17** (PR #25 à #31) :
  - points du graphe tournés comme les images ;
  - labels sans décalage d'un demi-pixel ;
  - erreur claire si le patch dépasse les fenêtres d'éval ou si une dalle n'est pas à 0,2 m ;
  - millésimes d'une même dalle dans le même fold ;
  - empreinte de la BD TOPO dans `metrics.json` ;
  - `uv.lock` et `sbatch/requirements.txt` figés.

  Les labels d'éval ont changé : les scores du pilote ne sont plus comparables aux prochains.
  Les empreintes de référence de l'index sont figées dans `configs/index.sha256` (PR #32) :
  `metrics.json` dit si un essai a été évalué sur cet index.
- **Vérifié localement avec SAM-Road** : lecture des données IGN, évaluation du fold 0 et rejet
  des modifications aux chemins figés. [Résultats du pilote](#pilote-local-du-2026-12-15).
- **Suivi Slurm** : `wait_wave.sh` testé avec `sacct` simulé. `.claude/settings.json` protège les
  chemins figés dans les outils d'édition et autorise les commandes de suivi.
- **Archives d'essai** : préparation, extraction, entraînement SAM-Road de 32 pas et évaluation
  vérifiés en local. Le commit et l'empreinte de la configuration figurent dans `metrics.json`.
- **Reprise des essais** : `trial_results.py` enregistre les jobs et relève les scores dont la
  provenance et le nombre de pas correspondent. Collecte vérifiée avec `sacct` simulé et les
  métriques du run local sur archive.
- **Wiki OKF** : fiches sources, pilotes, référence sur les A40 et vagues 001 et 002, au format
  OKF v0.3. [Index du wiki](wiki/index.md)
- **Skills** : `wiki-okf` (règles, gabarits des quatre types de page, `check_wiki.py` testé sur
  le wiki actuel), `slurm-trial` (archive, soumission, attente, collecte, échecs) et
  `autoresearch` (une vague, worktree par essai, témoin, fusion). `program.md` donne la
  direction et, depuis la phase 1, le budget, la référence et le seuil de bruit.
- **Job d'essai** : `sbatch/trial.slurm` déballe l'archive dans `$DS/runs/<job_id>/trial`,
  entraîne en DDP et écrit `metrics.json`. Le premier essai sur le cluster, le job 11206
  (500 pas, au commit 636c016), est allé de l'archive jusqu'à la collecte dans `results.tsv`
  (phase 0, étape 9). Un job plus long que sa limite se remet en file et reprend de son
  checkpoint (PR #49).
- **Entraînement et score SAM-Road++** : `edgerunner.train` et `edgerunner.validate`. Le modèle
  est réécrit d'après le papier sur la base de SAM-Road (MIT), sans le code des auteurs. La chaîne
  config, 2 pas, `last.ckpt`, `metrics.json` est testée sur CPU ; 20 pas en bf16 tournent sur la
  RTX A2000.
- **Règles d'autorisation de la boucle** (phase 0, étape 8) : dans `.claude/settings.json`
  depuis le 2026-12-21.
- **Premier job sur le cluster, le 2026-12-21** : le debug 11163 (`just cluster debug`) a copié
  les régions BD TOPO, entraîné 20 pas en DDP sur 3 A40 et écrit un `metrics.json` complet.
  Il mesure 0,83 s par pas, avec un pic de mémoire GPU de 34,9 Gio sur 48. Deux correctifs en
  sont sortis (PR #48) :
  - seules les régions BD TOPO `bretagne` et `annot_depts` sont copiées. Avant, un export
    écrasait l'autre, et les labels des runs 7109, 7110, 9227 et 9281 perdaient environ
    1 100 tronçons par fold ;
  - le commit d'un run lancé depuis la copie du store est enregistré, au lieu de `unknown`.
- **Phase 1 terminée le 2026-12-23** : l'essai est un entraînement complet de 20 000 pas
  (environ 5 h sur 3 A40), sans budget court. Cinq graines de la référence (jobs 11207, 11230,
  11209, 11210 et 11211, commit 0bc9936) donnent un graph F1 moyen de 0,8148, un écart-type de
  0,0012 et un seuil de bruit de 0,0035 ([`program.md`](program.md)). L'étape 4, la
  vérification du substitut, n'a plus d'objet : l'essai et l'entraînement complet se confondent.
- **Vague 001, relue à la main** (phase 4, étape 1), contre le témoin 11207 (0,8159) :
  - LR constant : 0,7665 ;
  - Adam sans weight decay : 0,8170, sous le bruit.

  La montée suivie du cosinus est gardée, et rien n'est fusionné.
  [Journal du wiki](wiki/log.md)
- **Vague 002, relue à la main**, contre le même témoin :
  - montée seule, sans cosinus : 0,7854 ;
  - cosinus seul, sans montée : 0,8116, juste au-delà du seuil.

  Le cosinus porte l'essentiel du gain ; la base garde les deux, et rien n'est fusionné
  ([constat](wiki/findings/cosinus-20000-pas.md)).
- **Contrôle du protocole** (PR #58) : `sbatch/check_protocol.py` refuse dans le job d'essai une
  config qui change une clé de protocole, avant l'entraînement, puis un score calculé sur
  d'autres patches. Les skills le lancent avant l'archive.
- **Confirmation à la graine 43** : `program.md` ne fusionne un gain qu'une fois confirmé à une
  deuxième graine. La skill autoresearch en fait une vague de confirmation, qui suit la vague où
  le candidat est apparu.
- **Prochaines étapes** :
  - d'autres vagues relues une par une (phase 4, étape 1) ;
  - avant les nuits en autonome, figer `sbatch/trial.slurm` et `sbatch/check_protocol.py`
    (`frozen.txt`, règles `deny` de `.claude/settings.json`) et autoriser
    `python sbatch/check_protocol.py` et `git merge --no-ff --no-edit ar/*` ;
  - puis les nuits en autonome (étape 2). `sbatch/autoresearch_loop.sh` borne la nuit
    (`AUTORESEARCH_HOURS` ou `AUTORESEARCH_UNTIL`) et ne démarre pas une vague qui finirait
    après (`AUTORESEARCH_WAVE_HOURS`, 5,5 h par défaut).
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
│   ├── trial_snapshot.py # prépare et vérifie l'archive du commit et de la configuration
│   ├── trial_results.py  # enregistre les jobs, reprend la vague et vérifie les scores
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
- Reprise : `trial_results.py record` écrit l'identifiant de chaque job dans `results.tsv` dès
  la soumission. `pending` retrouve la vague et `collect` rapproche ses états finaux des
  `metrics.json` concernés.

## Phase 0 : préparer le repo et le cluster

La phase est terminée quand un job Slurm lancé à la main extrait un commit, entraîne SAM-Road++
sur un budget court et écrit un `metrics.json` contenant le graph F1 et le hash du commit.

Prérequis SAM-Road++, repris de l'audit (§9) :

- licence réglée (demande aux auteurs ou avis juridique), ou réécriture d'après le papier
  acceptée : fait, la réécriture de `src/edgerunner/models/`, qui n'utilise pas leur code, est
  acceptée depuis le 2026-12-21 ;
- config d'entraînement reconstruite (clés de SAM-Road et réglages du §5.3 du papier) : fait,
  `configs/train.yaml`, réglages convertis en mètres ;
- `detectron2` et `wandb` neutralisés : fait, `vitdet` n'est pas importé et `wandb` est factice ;
- coût du rééchantillonnage mesuré : vectorisé, 3 ms par pas sur la RTX A2000 (4 patches de
  1 024 px, 600 nœuds, rayon de 20 px), plus 2,5 ms pour l'extended-line, à confirmer sur une A40 ;
- adaptateur d'inférence de SAM-Road++ vers le calcul du score dans `edgerunner.evaluate` : fait,
  `models/inference.py`.

Étapes :

1. Vérifier avec les administrateurs du cluster : un processus long est-il toléré sur le nœud de
   connexion, et ce nœud a-t-il accès à Internet (Claude Code en a besoin) ?
2. Installer Claude Code sur le nœud de connexion et le lancer dans `tmux` : `bash sbatch/claude.sh`
   vérifie l'env conda, les sous-modules, Slurm et le store, puis ouvre la session (README,
   « Lancer la boucle autoresearch »).
3. Lister les chemins figés dans `frozen.txt` :
   - le calcul du graph F1 (`src/edgerunner/metrics.py`) et le script d'évaluation ;
   - les labels (`src/edgerunner/data/{labels,roads}.py`) et les folds
     (`src/edgerunner/data/index.py`, et les empreintes des index de référence dans
     `configs/index.sha256`) ;
   - les seuils et la tolérance de l'évaluation ;
   - les versions des dépendances (`uv.lock`, `sbatch/requirements.txt`) : OpenCV, Shapely,
     SciPy et GDAL tracent les labels et calculent les scores.

   Décrire la zone modifiable dans `CLAUDE.md` : modèle, pertes, `data/augment.py`, config
   d'entraînement.
4. Préparer l'archive du commit et de la config avec `trial_snapshot.py`. L'archive inclut les
   sous-modules épinglés. L'extraction vérifie les empreintes et écrit les fichiers sur le store.
   Relier `sbatch/trial.slurm` à cette archive pour extraire le code dans
   `$DS/runs/<job_id>/src`, réutiliser la copie NVMe de `common.sh`, entraîner sur N pas avec
   `run_ddp` et lancer l'évaluation.

   La répétition locale avec SAM-Road a terminé les 32 pas depuis une archive et écrit les
   métriques avec la provenance attendue. Un test simule un store qui refuse les modifications
   de droits et de dates. `sbatch/trial.slurm` est écrit : le code de l'essai est déballé dans
   `$DS/runs/<job_id>/trial/src`, et `tests/test_trial_job.py` le lance sans Slurm (faux `srun`,
   CPU), de l'archive jusqu'à la collecte. Reste à le lancer sur le cluster.
5. Faire écrire `$DS/runs/<job_id>/metrics.json` par le script d'évaluation figé : graph F1
   (précision, rappel), scores secondaires (AP route, AP carrefours, F1 topo), hash du commit,
   hash de la config, graine, nombre de pas.
6. Écrire `sbatch/wait_wave.sh` : il prend une liste d'identifiants de jobs et ne rend la main
   que lorsque tous sont terminés, avec leur état final.
7. Écrire `sbatch/check_frozen.sh` : il compare les fichiers modifiés par un commit à
   `frozen.txt` et échoue s'il y a recoupement.
8. Régler `.claude/settings.json` : autoriser `sbatch`, `squeue`, `sacct`, `scancel`, `git` et
   les trois scripts ; refuser l'écriture sur les chemins figés.

   Déjà en place : le refus d'écriture sur les chemins figés, et les autorisations de `squeue`,
   `sacct`, `check_frozen.sh`, `wait_wave.sh`, `git diff`, `git log`, `git rev-parse` et
   `git status`. Restent à ajouter à la main, car Claude Code ne peut pas modifier ce fichier :
   - commandes : `bash sbatch/submit.sh trial *`, `python sbatch/trial_snapshot.py *`,
     `python sbatch/trial_results.py *`, `python -m compileall *`,
     `python .claude/skills/wiki-okf/scripts/check_wiki.py *`, `scancel *`,
     `git worktree *`, `git -C .worktrees/* add *`, `git -C .worktrees/* commit *`,
     `git add *`, `git commit *` et `git merge --ff-only *` ;
   - fichiers : `Edit(/.worktrees/**)` pour les essais, `Edit(/.waves/**)` pour les états des
     vagues (redirection de `wait_wave.sh`) et `Edit(/wiki/**)` pour le wiki.

   Les skills écrivent les commandes sous ces formes, Claude Code étant lancé avec l'env conda
   activé. `sbatch` n'a pas besoin de règle : `submit.sh` l'appelle lui-même. En mode `dontAsk`,
   celui de `sbatch/autoresearch_loop.sh`, une commande sans règle est refusée sans question, et
   le journal de la boucle la nomme. Un premier appel de la boucle sur le nœud de connexion dira
   s'il manque une règle.

   `claude -p` n'applique les règles `allow` du projet qu'à un dossier de confiance : lancer
   `claude` une fois en interactif dans le checkout de référence et accepter la boîte de
   dialogue. Sinon, le mode `dontAsk` refuse tout, et `autoresearch_loop.sh` s'arrête dès le
   premier appel. [Permissions de Claude Code](https://code.claude.com/docs/en/permissions)

   Les règles `deny` sont relatives à la racine du dépôt et ne couvrent pas les copies des
   fichiers figés dans `.worktrees/`. `check_frozen.sh` les garde, avant toute archive et toute
   fusion. Pour une seconde barrière, ajouter une règle `Edit(/.worktrees/*/<chemin>)` par
   chemin figé.
9. Tester à la main : un job normal, puis un commit qui modifie le script d'évaluation, qui doit
   être rejeté.

   Le rejet est vérifié en local sur de vrais commits. `trial_snapshot.py prepare` refuse le
   commit de #7, qui modifie `labels.py` et `transforms.py`, sans écrire d'archive. Il archive
   `main` sans erreur. Reste le job normal sur le cluster.

## Phase 1 : référence et calibrage du budget court

La phase est terminée quand trois valeurs sont fixées : le graph F1 de référence, le seuil de
bruit et le nombre de pas d'un essai.

1. Contrôler l'installation. Si l'usage de Global-Scale est autorisé (audit, §9 point 2),
   reproduire un score publié de SAM-Road++ (audit, §6). Puis lancer un entraînement complet de
   référence : folds 1 à 4 en entraînement, graph F1 sur le fold 0.
2. Choisir un budget court candidat, par exemple 5 à 10 % des pas d'un entraînement complet.
   - SAM-Road++ tourne à 0,83 s par pas en DDP sur 1 nœud × 3 A40, avec un batch de 4 par
     GPU : environ 4 300 pas par heure, pour un pic de mémoire de 34,9 Gio sur 48 (debug 11163,
     2026-12-21). Le démarrage d'un job, surtout la copie des données sur le NVMe, s'y ajoute :
     17 à 24 min mesurées avec SAM-Road.
   - Avec les 20 000 pas de `configs/train.yaml`, un entraînement complet prend environ 4,6 h et
     tient dans la limite de 6 h d'un job, démarrage compris.
   - 5 à 10 % de ce total font 1 000 à 2 000 pas, soit 14 à 28 min d'entraînement. Le démarrage
     pèse alors autant que l'entraînement.
3. Mesurer le bruit : lancer la config de référence au budget court avec 3 à 5 graines
   différentes. L'écart-type du graph F1 donne le seuil en dessous duquel un gain ne compte pas.
   Depuis le 2026-12-21, cette config utilise la montée + cosinus : sur le pilote local,
   l'optimiseur de l'article laissait la plupart des graphes vides au budget court
   ([pilote SAM-Road++](#pilote-sam-road-du-2026-12-21)). Vérifier ce choix au budget court des
   A40, contre l'optimiseur de l'article, avant de fixer la référence. Compter à part les essais dont
   l'AP route reste sous 0,15 : un tel essai mesure un échec d'apprentissage, pas l'effet d'une
   variante.
4. Vérifier le substitut : prendre 3 à 5 variantes dont le classement en entraînement complet
   est connu, les lancer au budget court et comparer l'ordre. Si l'ordre diffère, allonger le
   budget. Aucun classement n'existe encore pour SAM-Road++ : il faut d'abord le mesurer en
   entraînement complet.
5. Noter ces valeurs dans `program.md` et dans `wiki/index.md`, avec le matériel utilisé
   (1 nœud × 3 A40).

`sbatch/calibrate.py` prépare, soumet et résume les essais des étapes 1 à 3. Il donne une config
et une archive par variante et par graine, enregistre les jobs dans `results.tsv`, et calcule
la moyenne et l'écart-type du graph F1 par variante, échecs d'apprentissage comptés à part
(README, « Calibrer la phase 1 »).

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
| IGN, mêmes 16 patches, témoins | 1 024 | 3 | 0,493 en moyenne |

À 256 pas sur IGN, les quatre graphes sont vides aux seuils fixés. À 1 024 pas, les graines
42, 43 et 44 atteignent respectivement 0,564, 0,545 et 0,369 de graph F1, soit un écart-type
de 0,108 sur ces trois essais. Ils utilisent la même configuration d'entraînement hors graine
et les mêmes patches de Carhaix. Le rapport d'inférence SAM-Road et le calcul sur `main`
donnent les mêmes scores du graphe pour la graine 42. Le budget court et le bruit entre graines
restent à mesurer sur la référence SAM-Road++ et les folds officiels.

Les étapes 3, 6 et 7 de la phase 0 sont vérifiées en local. L'étape 5 produit un `metrics.json`
avec la provenance et les métriques sur le pilote. Les permissions de soumission et d'annulation
seront réglées avec `trial.slurm`. Il reste à vérifier l'enchaînement sur SLURM.

### Pilote SAM-Road++ du 2026-12-21

Même jeu, mêmes 16 patches de Carhaix et même matériel. 1 024 pas en batch 1, avec les labels
corrigés le 2026-12-17. Seize essais sur les graines 42 à 46 croisent l'optimiseur et les apports
de SAM-Road++. [Compte rendu dans le wiki](wiki/experiments/pilote-samroadpp.md)

| Variante | Graines | Graph F1 moyen | Graphes vides |
| --- | ---: | ---: | ---: |
| SAM-Road++, optimiseur de l'article (config d'alors) | 5 | 0,072 | 4 |
| SAM-Road++, montée + cosinus (recette du pilote SAM-Road) | 5 | 0,403 | 2 |
| Sans les apports, montée + cosinus | 5 | 0,458 | 0 |

Un graphe vide va le plus souvent de pair avec une AP route entre 0,10 et 0,15 : le masque n'a
pas appris. À ce budget, la dispersion entre graines domine, et les apports de SAM-Road++ ne
gagnent rien. Le batch de 12 des A40 peut changer ces conclusions : la phase 1 doit les
vérifier.

## Phase 2 : créer le wiki au format OKF

La phase est terminée quand `wiki/` est un bundle OKF valide qui contient les leçons des essais
de la phase 1.

### Les règles OKF à respecter

- Un concept = un fichier `.md` avec un en-tête YAML suivi de Markdown.
- `type` identifie un concept. `title`, `description`, `tags` et `generated` décrivent le
  contenu et la date de sa rédaction.
- `index.md` et `log.md` sont des noms réservés : le premier liste le contenu d'un dossier, le
  second tient l'historique daté.
- Les liens Markdown peuvent être relatifs au fichier. Le wiki utilise cette forme pour que
  les liens fonctionnent aussi dans GitHub.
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
generated: {by: "example/agent", at: "2026-12-15T22:10:00Z"}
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

Les champs `x-ar-…` indiquent sur combien d'essais repose une conclusion. Les valeurs de
l'exemple sont fictives. [Spécification OKF v0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md)

### Étapes

1. Créer `wiki/index.md` avec `okf_version: "0.3"`, un titre, une description, le matériel et
   les valeurs de la phase 1, puis un `index.md` par sous-dossier.
2. Premier chargement : faire écrire à Claude Code les pages `Technique` et `Finding` issues des
   essais de la phase 1.
3. Déposer dans `raw/` les papiers de référence : SAM-Road, SAM-Road++, Segment Anything,
   Sat2Graph et quelques papiers récents d'extraction de routes. Faire ensuite créer les pages
   `Source`. Le hook pre-commit refuse les fichiers de plus de 1.5 Mo : garder les gros PDF hors
   de git et n'en versionner que la note.
4. Valider le bundle avec le [validateur de référence v0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/skills/okf-generate/scripts/validate.py).

Le premier bundle contient six fiches de lecture, un compte rendu du pilote de Carhaix et les
mesures qui étayent le constat sur le budget. Les PDF sont rangés dans `raw/papers/` en local.
Le validateur de référence passe avec `--strict`. Les leçons issues de la référence sur le
cluster viendront compléter le wiki. [Index du wiki](wiki/index.md)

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
| `wiki-okf` | Règles OKF, gabarits de pages, lecture avant essai, écriture après, lint | Gabarits de pages, `scripts/check_wiki.py` |

Les trois skills sont écrites. Le script de `wiki-okf` vérifie ce que le validateur OKF ne voit
pas : un dossier par type de page, champs `x-ar-*`, mesures copiées dans `wiki/references/`,
notes, liens, index et journal. `tests/test_wiki.py` le vérifie sur un wiki minimal, sur les
gabarits remplis et sur `wiki/`. Par rapport au déroulé ci-dessous, `autoresearch` prépare chaque
essai dans un worktree git, pour que le checkout de référence copié par `submit.sh` reste sur la
base, et lit les scores dans `results.tsv` après la vérification de `trial_results.py collect`.
`program.md` donne la direction de recherche et les valeurs de la vague ; celles de la phase 1
restent à remplir.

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
5. Attends la fin de la vague avec sbatch/wait_wave.sh, par tranches de
   540 s au plus. N'interroge pas squeue en boucle.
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

- en interactif, dans `tmux` : `export WAIT_WAVE_TIMEOUT_SECONDS=540`, `claude`, puis
  `/autoresearch` ;
- en script : `AUTORESEARCH_UNTIL=07:00 bash sbatch/autoresearch_loop.sh` relance
  `claude -p --permission-mode dontAsk` toutes les 15 min. Chaque appel lance une vague ou
  reprend celle en cours, dans la limite d'un budget par appel et d'un nombre d'appels.

Une commande de Claude Code s'arrête au bout de 10 min, alors qu'une vague dure environ une
heure. `wait_wave.sh` attend donc 540 s au plus. Son code 124 veut dire que la vague tourne
encore : la session interactive relance l'attente, et l'appel scripté se termine, le suivant
reprendra. Le README (« Lancer la boucle autoresearch ») détaille le script, et la
[documentation des permissions](https://code.claude.com/docs/en/permissions) la syntaxe des
règles.

## Phase 4 : faire tourner la boucle sur Slurm

Depuis la phase 1, un essai est un entraînement complet de 20 000 pas. La phase est terminée
quand un gain se confirme à une deuxième graine et entre dans la branche de recherche.

1. Démarrer petit : des vagues de 2 à 4 essais, relues une par une, pour corriger les skills.
2. Passer en autonome : enchaîner les vagues la nuit, avec un plafond de jobs simultanés et un
   plafond d'heures GPU par nuit écrits dans `program.md`.

   `sbatch/autoresearch_loop.sh` borne la nuit (`AUTORESEARCH_HOURS` ou `AUTORESEARCH_UNTIL`).
   Il ne démarre pas une vague qui finirait après, d'après sa durée attendue
   (`AUTORESEARCH_WAVE_HOURS`). À 20 000 pas, une vague de trois essais occupe 9 A40 pendant
   environ 5,5 h, soit près de 50 heures GPU. Une nuit de 10 h n'en contient donc qu'une : deux
   vagues à la suite demandent 11 h.
3. Tous les 3 à 5 vagues, faire une passe de lint du wiki :
   - trancher les pages qui se contredisent par un nouvel essai ;
   - retester avec d'autres graines les conclusions en confiance `low` ;
   - passer en `status: deprecated` les pistes abandonnées, avec `superseded_by` ;
   - signaler les liens cassés et les pages orphelines.
4. Chaque matin : lire `wiki/log.md`, valider les `Finding` solides (champ `verified`), ajuster
   `program.md`.
5. Chaque semaine : relancer la tête de la branche de recherche sur les graines 44 à 46 et
   comparer au graph F1 de référence (0,8148, moyenne de cinq graines). Cette mesure dit si les
   gains confirmés sur deux graines s'additionnent et tiennent sur d'autres graines.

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
| Code de SAM-Road++ sans licence | Réécriture d'après le papier, acceptée le 2026-12-21 ; aucun code repris du dépôt des auteurs |
| Le budget court classe mal les variantes | Calibrage de la phase 1, confirmation hebdomadaire en entraînement complet |
| Fausse leçon tirée d'un essai bruité | Seuil de bruit, témoin dans chaque vague, champs `x-ar-trials` et `x-ar-confidence` |
| Job exécuté avec le mauvais code | Extraction du commit dans `$DS/runs/<job_id>/src`, hash vérifié dans `metrics.json` |
| L'agent modifie l'évaluation ou les labels pour gagner | Écriture refusée dans `settings.json`, `check_frozen.sh` avant soumission et avant fusion |
| Gain obtenu en changeant les seuils d'inférence ou les clés de protocole | Tolérance de l'évaluation dans la zone figée ; `sbatch/check_protocol.py` refuse dans le job, avant l'entraînement, une config qui change `infer`, `gsd`, `patch_size`, les folds ou les labels, puis un score calculé sur d'autres patches |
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
- [x] La licence de SAM-Road++ est-elle obtenue ? Non, mais la réécriture d'après le papier, sans
  le code des auteurs, est acceptée depuis le 2026-12-21 (audit, §9 point 1).
- [ ] L'usage de Global-Scale est-il autorisé, pour contrôler l'installation sur un score publié ?
- [x] Combien de GPU en parallèle et quel plafond d'heures GPU par nuit ? Un job utilise
  1 nœud × 3 A40, sur les partitions `jz` et `jz-nvme`, partagées avec d'autres équipes.
  `program.md` fixe 3 jobs simultanés et 120 heures GPU par nuit, soit deux vagues de trois
  essais (PR #61).
- [ ] Le nœud de connexion accepte-t-il un processus long avec accès à Internet ?
- [x] Durée d'un entraînement complet, pour dimensionner le budget court ? 20 000 pas, environ
  5 h sur 3 A40 (0,83 s par pas, debug 11163). La phase 1 a gardé ce budget pour chaque essai :
  il n'y a pas de budget court.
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
