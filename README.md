# EdgeRunner — SAM-Road++

[![CI](https://github.com/speillet/EdgeRunner/actions/workflows/ci.yml/badge.svg)](https://github.com/speillet/EdgeRunner/actions/workflows/ci.yml)

Extraction du réseau routier sur les orthophotos IGN BD ORTHO (COG 0.20 m), avec des labels tirés
de la BD TOPO **à la volée**. Le dépôt prépare l'adaptation de
[SAM-Road++](https://github.com/earth-insights/samroadplus) (CVPR 2025) aux données IGN, par
expériences reproductibles sur le cluster SLURM.

- Feuille de route : [ROADMAP.md](ROADMAP.md) (boucle autoresearch sur Slurm, wiki au format
  OKF, graph F1 à 5 m à maximiser).
- Audit de SAM-Road++ (licences, prérequis manquants) :
  [docs/audit_phase1.md](docs/audit_phase1.md).
- Feuilles de route précédentes : SAM-Road++ Autoresearch HPC
  ([docs/archive/ROADMAP_SAM-Road++.md](docs/archive/ROADMAP_SAM-Road++.md)) et SAM-Road, avec le
  journal des runs jusqu'au 2026-12-15
  ([docs/archive/ROADMAP_SAM-Road.md](docs/archive/ROADMAP_SAM-Road.md)).

`main` contient le pipeline IGN, le calcul du score de validation et les scripts SLURM.
La branche `SAM-Road` (commit `d481854`, code des runs jusqu'au job 9281) fournit le modèle de
référence, son entraînement Lightning et son rapport d'inférence. L'intégration de SAM-Road++
dépend des prérequis de l'audit.

## Démarrage

```bash
uv tool install rust-just   # une fois (ou : uvx --from rust-just just <recette>)
just setup                  # submodule sam_road, env Python, hooks git, checkpoint SAM ViT-B
just toy                    # jeu synthétique dans data/toy
just smoke data_root=data/toy   # overlays des labels, stats, débit : vérifie que tout tourne
```

## Arborescence

```text
EdgeRunner/
├── Justfile                     une recette par action : setup, toy, test, unit, fmt, smoke, train, validate, index, cluster
├── pyproject.toml / uv.lock     paquet `edgerunner`, dépendances figées (uv), config ruff et pyright
├── .python-version              Python 3.12, le même partout (local, cluster, CI)
├── .pre-commit-config.yaml      hooks avant chaque commit (ruff, format, YAML, gros fichiers, export de uv.lock)
├── .github/workflows/ci.yml     CI : `just test` + hooks à chaque push et PR
├── configs/
│   ├── data.yaml                données, patches, labels, augmentation, clés amont du générateur de labels
│   └── train.yaml               SAM-Road++ : pas, modèle, optimiseur, extraction du graphe, Trainer
├── src/edgerunner/
│   ├── __init__.py                   px(m, gsd) et resolver ${px:…} : distances en mètres → pixels
│   ├── _sam_road.py                  pont vers third_party/sam_road (graph_utils, GraphLabelGenerator)
│   ├── data/
│   │   ├── roads.py                  lecture BD TOPO par emprise de dalle (GeoParquet, filtres)
│   │   ├── labels.py                 masques + graphe d'un patch, cibles topo via sam_road
│   │   ├── dataset.py                orchestration du dataset et make_loaders
│   │   ├── raster.py                 lecture COG, transformations et cache LRU par processus
│   │   ├── sampling.py               fenêtres aléatoires, grille d'éval et isolation du RNG amont
│   │   ├── transforms.py             visibilité des paires topologiques, miroir des points
│   │   ├── augment.py                augmentation de couleur d'un batch (CPU ou GPU)
│   │   ├── types.py                  contrats TypedDict : Targets, Sample, Batch
│   │   ├── batch.py                  collate typé, padding des points
│   │   ├── index.py                  tiles.parquet + windows.parquet, folds de road_graph_extractor
│   │   └── toy.py                    générateur de données synthétiques au format réel
│   ├── models/
│   │   ├── samroadpp.py              SAM-Road++ : module Lightning sur la base de SAM-Road
│   │   ├── topology.py               rééchantillonnage des nœuds, extended-line, classifieur de connectivité
│   │   ├── inference.py              graphe d'un patch, adaptateur pour evaluate, rechargement des checkpoints
│   │   ├── losses.py, schedule.py    pertes hors pixels sans image, planning du LR, groupes de weight decay
│   │   └── upstream.py               chargement du model.py de sam_road (sous-module sam)
│   ├── train.py                      entraînement pendant `steps` pas, last.ckpt
│   ├── validate.py                   metrics.json d'un checkpoint via evaluate
│   ├── report.py                     rapport visuel d'un checkpoint : graphe prédit face à la BD TOPO
│   ├── tracking.py                   scores finaux dans TensorBoard, tâche ClearML facultative
│   ├── debug.py                      debug seulement : 20 pas, score sur 8 patches, debug.json
│   ├── evaluate.py                   score et provenance d'un essai sur le fold 0
│   ├── metrics.py                    scores du graphe (tolérance en mètres), des masques et de la topologie
│   └── smoke.py                      overlays PNG, stats des labels, débit du DataLoader
├── tests/                       tests CPU sur le jeu synthétique (pytest)
├── sbatch/                      jobs SLURM du cluster interne (1 nœud × 3 A40)
│   ├── smoke.slurm                   contrôle des données sur un nœud (CPU)
│   ├── trial.slurm                   un essai : archive déballée, entraînement DDP, metrics.json
│   ├── debug.slurm                   debug seulement : le pipeline d'un essai en quelques minutes
│   ├── report.slurm                  rapport visuel d'un run sur 1 A40 ($DS/runs/<job_id>/report)
│   ├── check_frozen.sh                vérification des fichiers d'évaluation et des labels
│   ├── check_rules.py                 commandes des skills que les règles allow ne couvrent pas
│   ├── check_protocol.py              clés de protocole d'un essai et patches de son score
│   ├── wait_wave.sh                   attente et états finaux d'une liste de jobs
│   ├── trial_snapshot.py              archive d'un commit, de ses sous-modules et de sa config
│   ├── trial_results.py               reprise des jobs et collecte des scores vérifiés
│   ├── autoresearch_loop.sh           boucle de nuit : relance claude -p, une vague par appel
│   ├── calibrate.py                   phase 1 : graines et variantes de la référence, résumé
│   ├── claude.sh                      Claude Code sur le nœud de connexion : vérifications, env, tmux
│   ├── common.sh                     commun : env conda, index, copie sur le NVMe, run_ddp (srun + NCCL)
│   ├── stage_data.sh                 copie NVMe sur un nœud, testable sans SLURM
│   ├── setup_env.sh                  env conda des jobs (une fois, puis après chaque changement de uv.lock)
│   ├── submit.sh                     copie du code sur le store puis sbatch (les jobs ne lisent pas /home)
│   ├── describe_trial.py             nom et commentaire Slurm d'un essai : graine, variante, paramètres changés
│   └── requirements.txt              versions et hashes de uv.lock pour l'env conda (généré par pre-commit)
├── third_party/sam_road/        submodule htcr/sam_road (MIT), figé, jamais modifié
├── docs/                        audit de SAM-Road++, anciennes feuilles de route
├── wiki/                        sources et mesures des essais au format OKF
└── README.md, ROADMAP.md, LICENSE, CITATION.cff
```

Les données, les poids et les résultats locaux sont ignorés par Git dans `data/`,
`checkpoints/` et `outputs/`.

## Score d'un essai

L'adaptateur fournit à [`edgerunner.evaluate`](src/edgerunner/evaluate.py) les probabilités des
masques et le graphe prédits à partir des images. Le score de topologie interroge ensuite les
paires BD TOPO. Le fold 0 et la tolérance de 5 m sont fixes. Le fichier `metrics.json` associe
les scores au commit, à la configuration d'entraînement, au nombre de pas et aux empreintes des
index et des patches de validation. `index_matches_reference` dit si les index sont ceux de
référence, dont les empreintes sont dans `configs/index.sha256` (`null` sans ce fichier).

Depuis le checkout de référence, `sbatch/check_frozen.sh <essai> <base>` compare les deux commits
aux chemins déclarés dans `frozen.txt`. La config d'un essai peut aussi écraser des clés de
`configs/data.yaml`, ce que ce script ne voit pas : `sbatch/check_protocol.py config <config>`
compare ses clés de protocole (`gsd`, `patch_size`, folds, labels, `infer`, réglages du calcul
par pas) à celles du checkout de référence. `sbatch/trial.slurm` le lance avant l'entraînement,
puis contrôle les patches du `metrics.json` produit (`check_protocol.py metrics`) : un score sur
d'autres patches devient `metrics.rejected.json` et le job échoue.

### Entraîner et scorer SAM-Road++

`edgerunner.train` entraîne SAM-Road++ pendant `steps` pas. La configuration est
[`configs/train.yaml`](configs/train.yaml), appliquée par-dessus `configs/data.yaml`. Le dossier
du run reçoit `config.yaml`, les journaux TensorBoard et `last.ckpt`. `edgerunner.validate` score
ce checkpoint avec `edgerunner.evaluate` et écrit `metrics.json`.

```bash
just train --config configs/train.yaml --out outputs/run data_root=/var/nvme/me/edgerunner steps=2000
just validate outputs/run/last.ckpt --config configs/train.yaml --out outputs/run
```

Le modèle ([`models/samroadpp.py`](src/edgerunner/models/samroadpp.py)) réécrit les deux apports
du [papier](https://arxiv.org/abs/2411.16733) sur la base de SAM-Road, car le code des auteurs n'a
pas de licence :

- **rééchantillonnage guidé par les nœuds**, à l'entraînement : chaque nœud cible rejoint le
  pixel le plus probable du masque prédit, à moins de 8 m ;
- **extended-line** : le classifieur lit le masque route le long de la paire et sur 8 m au-delà
  de chaque nœud.

Les réglages du papier, donnés à 1 m/px, sont convertis en mètres. Les écarts au papier sont
listés en tête du module.

### Journaux : TensorBoard et ClearML

Chaque run écrit ses journaux TensorBoard dans `<run>/tb`, c'est-à-dire `$DS/runs/<job_id>/tb`
pour un essai : `tensorboard --logdir <run>/tb`. On y trouve :

- les pertes d'entraînement à chaque pas journalisé (`train_*`) et le LR de chaque groupe de
  paramètres ;
- à chaque validation, les pertes (`val_*`), l'AP, l'IoU et le F1 de topologie, agrégés sur
  les GPU ;
- des images : les patches après augmentation, et les masques réels à côté des prédictions ;
- les hyperparamètres du modèle, provenance comprise ;
- après `edgerunner.validate`, les scores de `metrics.json` (graph F1, précision, rappel, AP,
  IoU) sous `final/<score>`, au pas du checkpoint.

ClearML est facultatif ([`tracking.py`](src/edgerunner/tracking.py)). Il s'active quand
`CLEARML_API_HOST` est défini, ou avec `CLEARML=1` ; `CLEARML=0` le coupe. Sur le cluster, les
clés vont dans `.env`, car les jobs ne lisent pas `~/clearml.conf` dans `/home` :

```bash
CLEARML_API_HOST=https://api.clearml.example:8008
CLEARML_WEB_HOST=https://app.clearml.example
CLEARML_FILES_HOST=https://files.clearml.example:8081
CLEARML_API_ACCESS_KEY=...
CLEARML_API_SECRET_KEY=...
```

- **La tâche :** sur le rang 0, `edgerunner.train` ouvre une tâche qui recopie TensorBoard
  (courbes et images) et la config. Son id va dans `<run>/clearml.json`. `edgerunner.validate`
  rouvre cette tâche et y ajoute les scores finaux en valeurs uniques.
- **Projets :** `road_extraction/EdgeRunner/SAMRoadPP`, avec les sous-projets `trials` pour
  `sbatch/trial.slurm` (tâche `trial_<job>_<commit>`) et `debug` pour `sbatch/debug.slurm`.
  `CLEARML_PROJECT` et `CLEARML_TASK_NAME` les remplacent.
- **Proxy :** `sbatch/common.sh` ajoute les hôtes ClearML à `no_proxy`, car le proxy HTTP du
  cluster refuse ses appels.
- **Panne :** une erreur de ClearML n'arrête jamais un run. Un serveur injoignable ou des clés
  refusées laissent un avertissement dans le journal du job, et TensorBoard reste complet.

La boucle autoresearch ne lit que `results.tsv` : TensorBoard et ClearML servent à suivre et à
comparer les runs, pas à décider.

### Rapport visuel d'un run

[`edgerunner.report`](src/edgerunner/report.py) montre le graphe prédit face à la BD TOPO,
patch par patch. C'est un diagnostic : le score du run reste son `metrics.json`. Le rapport est
porté de la branche `SAM-Road` sur le prédicteur de SAM-Road++.

```bash
just cluster report $DS/runs/<job_id>              # 1 A40 : $DS/runs/<job_id>/report/
just report outputs/run/last.ckpt --data-root data/toy --max-patches 8 --workers 0   # en local
```

- **Patches.** Par défaut, ce sont ceux de `metrics.json` : le fold 0 et le sous-ensemble de
  `configs/data.yaml`. Le rapport compte avec les fonctions de `edgerunner.evaluate` : ses
  scores sont donc ceux de `metrics.json`. `report.html` indique si les patches sont les mêmes.
- **Fichiers.** Le dossier `report/` reçoit :
  - `report.html`, à ouvrir dans un navigateur ;
  - `report.json` : les scores et les seuils de meilleur F1, jamais un `metrics.json` ;
  - `patches.csv` : une ligne par patch ;
  - `predictions.gpkg` : le graphe prédit et les emprises des patches, en EPSG:2154, à ouvrir
    dans QGIS sur l'orthophoto ;
  - `figures/` : les pires patches, des patches typiques et les meilleurs.
- **Figure d'un patch.** De gauche à droite :
  - l'image ;
  - le graphe prédit : en vert à moins de 5 m de la BD TOPO, en rouge sinon. La BD TOPO
    manquée est en bleu, la BD TOPO retrouvée en blanc ;
  - la probabilité de route, avec les carrefours détectés.
- **Options.**
  - `--infer clé=valeur` change les seuils ou les NMS de l'extraction du graphe. Les choisir
    sur le fold 0 reviendrait à les régler sur le fold noté.
  - `--folds` lit d'autres folds. `test` et `ext_test` demandent `--final`.
- **Code du modèle.** Sur le cluster, le job prend le code du modèle de l'essai
  (`trial/src`) quand il contient `edgerunner.report`. Sinon, il prend celui du checkout
  soumis. Il ne copie que les COG du fold 0.

## Ce que fait EdgeRunner, ce qui vient de l'amont

| Brique | Fournie par | Détail |
| --- | --- | --- |
| Cibles topologiques (points, paires voisines, connectées ou non) | sam_road `GraphLabelGenerator.sample_patch` | **EdgeRunner** réécrit seulement son `__init__` (`WindowGraphLabeler`) : graphe local au patch, rayons en mètres |
| Outils de graphe (igraph, croisements, subdivision, NMS, BFS) | sam_road `graph_utils.py` | utilisés tels quels (fichier identique dans SAM-Road++) |
| Lecture des images (fenêtre COG à la GSD voulue) | **EdgeRunner** `data/raster.py` | l'amont charge des PNG entiers en RAM |
| Lecture des routes (BD TOPO, filtres) | **EdgeRunner** `data/roads.py` | l'amont lit un graphe pickle pré-calculé |
| Masques route / keypoints et graphe du patch | **EdgeRunner** `data/labels.py` | l'amont lit des PNG pré-calculés |
| Tirage des patches, folds, fenêtres d'éval | **EdgeRunner** `data/sampling.py` + `dataset.py` | index `tiles.parquet` / `windows.parquet` |
| Index, COG, GeoParquet BD TOPO | road_graph_extractor | fichiers seulement, pas de code |

[_sam_road.py](src/edgerunner/_sam_road.py) ajoute `third_party/sam_road` au `sys.path` et charge
son `dataset.py` sous le nom `sam_road_dataset`. Le submodule reste identique à l'amont.
SAM-Road++ modifie ce générateur (il retire le bruit ajouté aux points tirés) : voir l'audit.

## Parcours d'un exemple

```text
index/tiles.parquet ──► tirage d'une dalle (au prorata de valid_frac) et d'une fenêtre
                         │  (refusée si < 50 % de pixels valides, lu sur overview)
                         ▼
cog/<dalle>.tif ───────► lecture de la seule fenêtre, rééchantillonnée à gsd   [raster.py]
bdtopo/troncon/ ───────► routes de l'emprise de la dalle, en cache par worker  [roads.py]
                         ▼
                         render_window : patch agrandi de 64 m → masque route 3 m,
                         keypoints (degré ≠ 2), graphe {(row, col): voisins}    [labels.py]
                         ▼
                         WindowGraphLabeler.sample_patch : points + paires     [labels.py → sam_road]
                         ▼
                         rot90 et miroir aléatoires, collate → batch            [dataset.py, batch.py]
```

Pourquoi la marge de 64 m : une route qui sort du patch garde ses vrais voisins, donc pas de
fausse extrémité au bord, et le BFS de sam_road peut sortir du patch puis y revenir.

Les zones sans image (masque GDAL ou RVB entièrement nul) sont marquées dans `pixel_valid` ; les paires
topologiques dont un point tombe dans ces zones sont ignorées. Les COG ouverts sont conservés dans
un cache LRU de 32 fichiers par dataset et worker (surcharge : `+data.raster_cache_size=16`).

En validation : fenêtres fixes de `windows.parquet`, découpées en patches, sans rotation, avec des
labels identiques d'une époque à l'autre.

## Configuration

Un seul fichier, [configs/data.yaml](configs/data.yaml). Toute clé se surcharge après la recette :
`just smoke data_root=data/toy gsd=0.8 patch_size=512`.

| Clé | Défaut | Rôle |
| --- | --- | --- |
| `data_root` | `data` | dossier des données (arborescence ci-dessous) |
| `gsd` / `patch_size` | 0.4 / 1024 | résolution des patches et taille (410 m de côté) |
| `neighbor_radius_m` | 64 | rayon du voisinage topologique, et marge de dessin des labels |
| `data.train_folds` / `data.val_folds` | 1–4 / 0 | folds de `tiles.parquet` utilisés |
| `data.labels.road_width_m` | 3.0 | largeur du masque route ; `null` = largeur BD TOPO |
| `data.flip` | true | miroir aléatoire après la rotation, en entraînement (8 orientations) |
| `augment.*` | 80 % des images | couleur des batchs d'entraînement : luminosité, contraste, saturation, teinte, gamma, flou |
| `upstream.*` | clés amont | config lue par le générateur de labels (mêmes noms dans SAM-Road et SAM-Road++) ; rayons en `${px:…}` |

Les distances sont écrites en mètres et converties par `${px:m,${gsd}}`. Passer de
`gsd=0.4 patch_size=1024` à `gsd=0.8 patch_size=512` garde la même géométrie au sol.

## Recettes

| Recette | Effet |
| --- | --- |
| `just setup` | submodule (https), `uv sync --locked`, hooks pre-commit, checkpoint SAM ViT-B |
| `just toy` | jeu synthétique dans `data/toy` |
| `just test` | tous les tests CPU, ruff, formatage, pyright : exactement ce que lance la CI |
| `just unit` | calculs en mémoire, sans jeu de données sur disque |
| `just fmt` | formate et corrige automatiquement le code |
| `just smoke data_root=/data` | overlays PNG, stats des labels, débit (`outputs/smoke`) |
| `just debug [clé=valeur…]` | debug seulement : 20 pas sur le GPU local, sans SLURM, puis le score (§ Debug) |
| `just report <ckpt> [options]` | rapport visuel d'un checkpoint : graphe prédit face à la BD TOPO (§ Rapport visuel d'un run) |
| `just index <cog_dir> <out>` | index des COG avec les folds de road_graph_extractor |
| `just cluster smoke [clé=valeur…]` | `sbatch/submit.sh` : copie du code sur le store, puis job SLURM (§ Cluster) |
| `just cluster debug [clé=valeur…]` | debug seulement : le même pipeline sur 1 nœud × 3 A40, en quelques minutes (§ Debug) |
| `just cluster report $DS/runs/<job_id>` | le rapport visuel d'un run sur 1 A40, dans `$DS/runs/<job_id>/report` |

## Données attendues (`data_root`)

```text
data_root/
  index/tiles.parquet     tile_id, uri, fold, width, height, valid_frac, geometry (emprise L93)
  index/windows.parquet   fenêtres d'éval : tile_id, fold, row_off, col_off, size
  cog/<uri>               COG RVB uint8 0.20 m avec overviews
  bdtopo/troncon/         GeoParquet hive dept=XX : geometry WKB, struct bbox, attributs BD TOPO
```

Les vraies données sont produites par road_graph_extractor (seuls les fichiers sont utilisés).
Tant que son index n'est pas copié sur le store, `just index` le reconstruit à l'identique :
40 zones bretonnes de 5 dalles, folds `0`…`4` (29 à 39 dalles chacun), `test` (20 dalles, une
zone par département, jamais utilisé pendant la mise au point) et `ext_test` (69 dalles
annotées de 14 autres départements). Vérifié sur `$DS/runs/1357/eval_fold0` et sur les
effectifs de sa documentation (259 dalles, 54 zones, 37 296 fenêtres).

## Cluster

Les jobs SLURM ne lisent pas `/home`, et git ne peut pas écrire sur le store (CIFS : `chmod`
refusé). Le clone reste donc dans `/home` ; l'env conda et une copie du code vont sur le store.
Une fois, puis après chaque changement de `uv.lock` :

```bash
cd ~/EdgeRunner && git pull
bash sbatch/setup_env.sh   # env conda sur le store, sous-modules sam_road
```

`setup_env.sh` crée l'env conda `/mnt/stores/store-DAI/tmp/speillet/envs/edgerunner` (autre
chemin : `CONDA_ENV=…`, à exporter aussi avant la soumission) : Python 3.12 de conda-forge, puis
exactement les versions et hashes de `uv.lock` (`sbatch/requirements.txt`, régénéré par le hook
pre-commit) et `edgerunner` en mode éditable. Les jobs refusent un env construit depuis un autre
`requirements.txt`.

Jobs : `bash sbatch/submit.sh <mode> [clé=valeur…]` (ou `just cluster <mode>`) copie le clone,
`.git` compris mais sans les fichiers ignorés, dans `/mnt/stores/store-DAI/tmp/speillet/EdgeRunner`
(autre chemin : `CODE=…`), puis lance `sbatch sbatch/<mode>.slurm` depuis cette copie. Le code
`0` ou `23` de rsync est accepté si toutes ses erreurs sont des droits ou dates refusés par le
store. Les variables de `.env` passent au job par son environnement ; le fichier n'est pas copié.

**Un job lit la copie à son démarrage** : soumettre remplace le code de la copie, y compris pour
les jobs encore en attente soumis depuis une autre branche (`SAM-Road`). Utiliser un autre
`CODE=…` tant que de tels jobs attendent ou tournent.

```bash
bash sbatch/submit.sh smoke     # CPU : overlays, stats des labels, débit depuis le NVMe ($OUT/smoke)
```

Chaque job lit `DS=/mnt/stores/store-DAI/pocs/datasets/road_graph_extractor` (modifiable par
variable d'environnement), prend l'index officiel s'il existe dans `$DS/index`, sinon le
reconstruit dans le dossier du run, copie les COG des folds 0–4 (`FOLDS=…` pour d'autres), la
BD TOPO de toutes les régions de `$DS/bdtopo/*/troncon` et le checkpoint SAM ViT-B sur le NVMe
du nœud (copie incrémentale, longue la première fois) et écrit dans `$DS/runs/<RUN_NAME>_<job>`.
Journal SLURM : `logs/<mode>_<id>.out` du clone, lien vers le `logs/` de la copie.

`common.sh` fournit aussi `run_ddp` (un rang par GPU via `srun`, NCCL en TCP sur `bond0` : certains
nœuds exposent un faux périphérique InfiniBand) pour les futurs jobs d'entraînement.

Sur le nœud de connexion, `sbatch/wait_wave.sh 12345 12346` attend les états finaux via `sacct`
et écrit un TSV avec l'état et le code de sortie de chaque job. Les échecs des jobs figurent dans
le TSV. Une erreur de comptabilité renvoie le code 2 et un délai d'attente dépassé renvoie 124.
Utiliser `12345_2` pour identifier une tâche de tableau. Régler la fréquence avec
`WAIT_WAVE_INTERVAL_SECONDS` (30 s par défaut) et, si nécessaire, la durée maximale avec
`WAIT_WAVE_TIMEOUT_SECONDS`. [Documentation de sacct](https://slurm.schedmd.com/sacct.html)

### Debug : vérifier le pipeline en quelques minutes

`edgerunner.debug` sert seulement au debug. Il reprend `configs/train.yaml` (ou `--config`) et la
réduit à 20 pas, avec une passe de validation aux pas 10 et 20. Il entraîne, score 8 patches du
fold 0 avec `edgerunner.validate`, puis écrit `debug.json` : temps par pas, heures que
prendraient les `steps` de la config à ce rythme, mémoire GPU maximale. Les `clé=valeur` passent
après les réglages du debug, mais un run de debug refuse plus de 200 pas : au-delà, c'est un
essai. Un score de debug ne compte jamais : ni archive, ni `results.tsv`.

```bash
just debug                      # GPU de cette machine, sans SLURM : data/toy, 512 px à 0,8 m/px
just debug data_root=/data steps=50   # autres données, plus de pas
just cluster debug              # 1 nœud × 3 A40 en DDP, config réelle, $DS/runs/debug_<job>
```

En local, `just debug` crée `data/toy` s'il manque et passe à 512 px à 0,8 m/px : 1 024 px à
0,4 m ne tiennent pas sur les 12 Go d'une RTX A2000, même avec un batch de 1. Le temps extrapolé
ne vaut alors pas pour un essai (`changed_from_config` dans `debug.json`).

`sbatch/debug.slurm` lance le code du checkout soumis, modifications non commitées comprises,
avec la config réelle et le DDP d'un essai. Il n'entraîne que sur le fold 1 : un nœud neuf ne
copie que les COG des folds 0 et 1. La limite est d'une heure ; la première copie sur un nœud
peut demander `SBATCH_TIMELIMIT=HH:MM:SS`. Son `debug.json` donne le temps par pas sur A40 : de
quoi choisir les `steps` d'un essai qui tienne dans les 6 h de `trial.slurm`.

### Préparer une archive d'essai

Avec les sous-modules initialisés, préparer l'archive depuis un checkout de référence. Les
variables désignent le commit de référence, le commit de l'essai, un fichier YAML et deux
nouveaux dossiers.

```bash
uv run python sbatch/trial_snapshot.py prepare \
  "$TRIAL_BASE" "$TRIAL_COMMIT" "$TRIAL_CONFIG" "$TRIAL_BUNDLE"
uv run python sbatch/trial_snapshot.py unpack "$TRIAL_BUNDLE" "$TRIAL_RUN"
```

`prepare` contrôle les chemins figés, archive les objets Git épinglés et copie la configuration.
`unpack` vérifie les empreintes avant de publier le dossier de l'essai avec `src/`, `train.yaml`
et `manifest.json`. L'extraction écrit les contenus avec les droits du store et ses dates
courantes. Le manifeste garde les commits et empreintes qui identifient l'essai.
[Documentation de git archive](https://git-scm.com/docs/git-archive)

### Lancer un essai

Depuis le checkout de référence, propre et sur la base de la vague, l'archive se soumet comme
les autres jobs :

```bash
bash sbatch/submit.sh trial "$TRIAL_BUNDLE"     # = just cluster trial "$TRIAL_BUNDLE"
just jobs                                       # mes jobs, avec ce que chaque essai change
```

Le job s'appelle `<graine>-<variante>`, par exemple `42-cosinus-seul`. `squeue` n'en affiche que
8 caractères par défaut (`42-cosin`). La variante est le nom du dossier de l'archive, sans numéro de vague
(`<NNN>-<k>-`) ni graine (`-s42`) : la choisir reconnaissable dès ses 5 premiers caractères.
Le commentaire Slurm du job donne la vague et les paramètres changés par rapport à la base, lus dans l'archive
par `sbatch/describe_trial.py` : `ar-002-planning: optim.warmup_frac=0.0 (base 0.03)`.

`sbatch/trial.slurm` déballe l'archive dans `$DS/runs/<job_id>/trial`, puis lance
`edgerunner.train` sur les 3 A40 du nœud avec le code de l'essai, pendant les `steps` de sa
config. `edgerunner.validate` écrit ensuite `$DS/runs/<job_id>/metrics.json` avec le commit du
manifeste. `TRIAL_RUNS` vaut donc `$DS/runs` pour la collecte. Les skills `slurm-trial` et
`autoresearch` (`.claude/skills/`) enchaînent ces étapes.

La limite du job est de 6 h ; `SBATCH_TIMELIMIT=HH:MM:SS` à la soumission l'allonge. Un
entraînement plus long que la limite continue quand même, dans le même job :

- **Avant la limite :** 5 min avant, Slurm envoie `SIGUSR1`. Lightning sauve alors
  `hpc_ckpt_<n>.ckpt` dans le dossier du run et remet le job en file, sous le même identifiant
  et au plus 3 fois.
- **Au redémarrage :** `edgerunner.train --resume` repart de ce checkpoint. Chaque redémarrage
  recopie les données et redémarre les processus (17 à 24 min), et le journal du job s'allonge
  au lieu d'être écrasé.
- **Job tué sans préavis** (nœud perdu, mémoire) : `ckpt/last.ckpt`, réécrit toutes les 30 min,
  sert de point de reprise.
- **À la fin :** ces checkpoints intermédiaires (environ 1 Go chacun) sont supprimés une fois
  `last.ckpt` écrit. `train.json` dit d'où le run est reparti (`resumed_from`, `slurm_restarts`).

Un run repris atteint le même nombre de pas, mais ne tire pas les mêmes patches après la reprise :
il n'est pas identique au bit près à un run sans interruption. Le score final n'est pas signalé
avant la limite : garder environ 15 min de marge pour lui.

### Reprendre et collecter les essais

Après la soumission d'un essai, enregistrer son identifiant, le manifeste de l'archive et le
nombre de pas prévu. `pending` retrouve les identifiants à reprendre dans une nouvelle session.

```bash
uv run python sbatch/trial_results.py record "$TRIAL_JOB_ID" "$TRIAL_BUNDLE/manifest.json" "$TRIAL_STEPS"
uv run python sbatch/trial_results.py pending
sbatch/wait_wave.sh "$TRIAL_JOB_ID" > "$TRIAL_WAVE"
uv run python sbatch/trial_results.py collect "$TRIAL_WAVE" "$TRIAL_RUNS"
```

`TRIAL_RUNS` contient les dossiers par identifiant de job. La collecte vérifie le commit,
l'empreinte de configuration, le nombre de pas et le protocole de validation dans chaque
`metrics.json` terminé. Les jobs échoués gardent leur état Slurm. La colonne de score vaut
`NA` pour ces jobs et pour les évaluations dont le graph F1 est indéfini. Une collecte invalide
laisse le registre prêt pour une nouvelle tentative.

### Calibrer la phase 1

`sbatch/calibrate.py` lance la config de référence sur plusieurs graines, avec ou sans variantes,
puis résume les scores. Sur le nœud de connexion, dans le checkout de référence propre et avec
l'env conda activé :

```bash
python sbatch/calibrate.py plan $DS/trials/calib-001 --steps 2000 --seeds 42 43 44 45 46 \
  --variant reference \
  --variant paper-optim optim.weight_decay=0.0 optim.warmup_frac=0.0 optim.min_lr_factor=1.0
python sbatch/calibrate.py submit $DS/trials/calib-001          # --limit N : N jobs au plus
sbatch/wait_wave.sh <jobs de plan.tsv> > .waves/calib-001.tsv
python sbatch/trial_results.py collect .waves/calib-001.tsv $DS/runs
python sbatch/calibrate.py summary $DS/trials/calib-001 --runs $DS/runs
```

- `plan` écrit une config par variante et par graine : le `configs/train.yaml` de HEAD, avec
  `steps`, `seed` et les réglages de la variante. Une clé inconnue est refusée. `plan` prépare
  ensuite l'archive de chaque essai, avec HEAD comme base et comme essai. Le tout est listé
  dans `plan.tsv`.
- `submit` soumet les archives qui ne l'ont pas encore été et enregistre chaque job dans
  `results.tsv`. Il refuse un checkout modifié, puisque `submit.sh` le copie comme
  infrastructure. L'entraînement complet de référence, plus long que les 6 h d'un job, continue
  par remises en file (« Lancer un essai ») ; `SBATCH_TIMELIMIT=HH:MM:SS` devant la commande
  évite ces redémarrages, si la partition accepte une limite plus longue.
- `summary` donne, par variante, la moyenne, l'écart-type et l'étendue du graph F1. Il compte à
  part les essais dont l'AP route reste sous 0,15 : un tel essai n'a pas appris le masque de
  route. Le seuil de bruit proposé est l'écart-type du graph F1 de la première variante, la
  référence, sans ses échecs d'apprentissage.

### Lancer la boucle autoresearch

L'agent est Claude Code lui-même : les skills `autoresearch`, `slurm-trial` et `wiki-okf` sont
son programme, et `program.md` lui donne la direction de recherche. Il tourne sur le nœud de
connexion, dans `tmux`, depuis le checkout de référence placé sur la branche de recherche, avec
l'env conda activé. Les worktrees des essais vont dans `.worktrees/` et les états des vagues dans
`.waves/`, tous deux ignorés par git.

`sbatch/claude.sh` prépare tout cela. Installer d'abord Claude Code sur le nœud de connexion
([installation](https://code.claude.com/docs/en/setup)), puis, depuis le checkout de référence :

```bash
bash sbatch/claude.sh          # interactif, session tmux edgerunner ; relancer pour s'y rattacher
bash sbatch/claude.sh loop     # boucle de nuit, session tmux edgerunner-loop
```

Le script s'arrête avec la marche à suivre s'il manque `claude`, l'env conda de
`sbatch/setup_env.sh` (ou s'il date d'un autre `requirements.txt`), les sous-modules, Slurm ou
`$DS/cog`. Il prévient si le checkout a des modifications non commitées ou si
`api.anthropic.com` ne répond pas (proxy). Il met l'env conda en tête du `PATH`, comme
`conda activate` : `python` est celui des règles `allow`. Il fixe `WAIT_WAVE_TIMEOUT_SECONDS`
à 540 s, car une commande de Claude Code s'arrête au bout de 10 min. Il transmet à la session tmux
`DS`, `CONDA_ENV`, les réglages `AUTORESEARCH_*` et les variables de proxy. Détacher la session :
`Ctrl-b d`.

- **En interactif**, pour relire les premières vagues une à une : `bash sbatch/claude.sh`, puis
  `/autoresearch`. Le premier lancement sert aussi à se connecter et à accepter la boîte de
  dialogue de confiance du dossier.

- **En autonome**, la nuit : `sbatch/autoresearch_loop.sh` relance `claude -p` en mode
  `dontAsk`, un appel toutes les 15 min.

  ```bash
  AUTORESEARCH_HOURS=10 bash sbatch/claude.sh loop      # ou AUTORESEARCH_UNTIL=07:00
  touch logs/autoresearch.stop                          # arrêt entre deux appels
  ```

  - Avant la première nuit, lancer `bash sbatch/claude.sh` une fois en interactif et accepter
    la boîte de dialogue de confiance. `claude -p` n'applique les règles `allow` du projet qu'à
    un dossier de confiance ; sinon, la boucle s'arrête dès le premier appel.
  - `program.md` doit exister : le script le vérifie avant d'ouvrir la session. À la fin de la
    boucle, la fenêtre tmux reste ouverte avec son code de sortie, jusqu'à `Entrée`.
  - **Règles d'autorisation :** avant d'ouvrir la session, `sbatch/check_rules.py` vérifie que
    les règles `allow` de `.claude/settings.json` couvrent chaque commande des blocs `bash` des
    skills, redirections comprises. Sinon, il liste les règles à ajouter, et la boucle ne démarre
    pas : en `dontAsk`, la première commande refusée arrêterait la vague, et la nuit avec elle.
  - Chaque appel lance une vague ou reprend celle en cours : l'état vit dans git, dans
    `results.tsv` et dans Slurm. Un appel peut donc se terminer pendant que ses jobs tournent.
  - **Fin de nuit :** `AUTORESEARCH_HOURS` la fixe à partir du lancement, `AUTORESEARCH_UNTIL` à
    une heure donnée ; avec les deux, la plus proche compte.
  - **Pas de vague qui déborde :** une vague ne démarre que si elle peut finir avant cette heure,
    d'après sa durée attendue, `AUTORESEARCH_WAVE_HOURS`. Par défaut 5,5 h : environ 4,6 h
    d'entraînement à 20 000 pas et 0,83 s par pas, plus le démarrage, les validations et le score
    final. Le journal donne l'heure de la dernière vague possible.
  - **Fin de boucle :** passé cette heure, le script relève la vague en cours, puis s'arrête. Des
    jobs restés en file d'attente peuvent encore la retarder.
  - `AUTORESEARCH_MAX_CALLS` (48 par défaut) borne le nombre d'appels, et
    `AUTORESEARCH_BUDGET_USD` (5 par défaut) le coût de chacun.
  - Le journal `logs/autoresearch_<date>.log` donne, pour chaque appel, son résultat, son coût
    et les commandes refusées. En mode `dontAsk`, toute commande qu'aucune règle `allow` de
    `.claude/settings.json` ne couvre est refusée sans question : une commande refusée signale
    une règle manquante.

Les règles `deny` de `.claude/settings.json` sont relatives à la racine du dépôt : elles ne
couvrent pas les copies des fichiers figés dans `.worktrees/`. La garde des essais reste
`check_frozen.sh`, que `trial_snapshot.py prepare` lance avant toute archive, puis la skill
avant toute fusion, et `check_protocol.py`, que le job d'essai lance sur la config et sur le score.

Les pièges déjà rencontrés sur ce cluster sont décrits dans l'ancienne feuille de route
(§6 Pièges connus, §7 Journal).

## Tests

`just unit` lance les tests de calculs sur de petits tableaux, sans générer de dataset : grille et
tirage des fenêtres, restauration du RNG NumPy, visibilité des paires, miroir des points, collate,
augmentation de couleur, métriques. Un test d'import vérifie que ces modules, ainsi que
`raster.py`, fonctionnent sans le sous-module SAM-Road et sans charger Lightning.

`just test` couvre aussi les intégrations : labels via l'adaptateur amont, petits rasters
(en mémoire et fichiers temporaires), GeoParquet synthétique, DataLoader multi-workers, config,
scripts de copie NVMe, de soumission et de suivi avec `rsync`, `sbatch` et `sacct` simulés.
Les tests d'archive utilisent aussi un dépôt et des sous-modules Git temporaires.

Les graines topologiques sont explicites : une graine par exemple de validation, et des graines
tirées du RNG local du worker en entraînement. L'adaptateur restaure l'état NumPy global même
si SAM-Road lève une exception. Cette isolation s'utilise par processus, pas depuis plusieurs
threads.

## Qualité du code

- **Avant chaque commit** : hooks pre-commit (installés par `just setup`) qui formatent et
  vérifient le code. Pour tout repasser : `uv run pre-commit run --all-files`.
- **À chaque push / PR** : la CI GitHub rejoue `just test` et les hooks (badge en haut).
- **Typage** : pyright en mode standard sur `src/`.
- **Environnement reproductible** : Python 3.12 (`.python-version`), `uv sync --locked` en local
  et en CI, env conda aux mêmes versions et hashes sur le cluster (`sbatch/requirements.txt`),
  torch en build CUDA 12.6 (compatible avec le driver des A40 ; CUDA 13 exigerait un driver ≥ 580).
  Les dépendances d'entraînement (Lightning, torchmetrics, TensorBoard, ClearML) restent dans
  `uv.lock` : SAM-Road++ les utilise aussi, et les retirer imposerait de reconstruire l'env conda.
- **Secrets** : `.env` et `clearml.conf` sont ignorés par git (le dépôt est public).

## Limites connues

- sam_road ne détecte pas un pont qui passe exactement sur un nœud.
- Le modèle SAM-Road++ est une réécriture d'après le papier, et non le code des auteurs, qui
  n'a pas de licence. Leur configuration d'entraînement n'est pas publiée :
  `configs/train.yaml` la reconstruit à partir du §5.3 du papier (voir l'audit).

## Licences et citation

| Élément | Licence |
| --- | --- |
| EdgeRunner (ce dépôt hors `third_party/`) | MIT ([LICENSE](LICENSE)) |
| `third_party/sam_road` (htcr) | MIT |
| `third_party/sam_road/sam` (fork de Segment Anything) | Apache-2.0 |
| Poids SAM ViT-B (`sam_vit_b_01ec64.pth`, Meta) | Apache-2.0 |
| SAM-Road++ (earth-insights/samroadplus) | **aucune déclarée** : aucun code repris ; `src/edgerunner/models/` réécrit le modèle d'après le papier |

Pour citer : [CITATION.cff](CITATION.cff) (bouton « Cite this repository » sur GitHub), qui
référence aussi les papiers SAM-Road, SAM-Road++ et Segment Anything.
