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
├── Justfile                     une recette par action : setup, toy, test, unit, fmt, smoke, index, cluster
├── pyproject.toml / uv.lock     paquet `edgerunner`, dépendances figées (uv), config ruff et pyright
├── .python-version              Python 3.12, le même partout (local, cluster, CI)
├── .pre-commit-config.yaml      hooks avant chaque commit (ruff, format, YAML, gros fichiers, export de uv.lock)
├── .github/workflows/ci.yml     CI : `just test` + hooks à chaque push et PR
├── configs/
│   └── data.yaml                données, patches, labels, augmentation, clés amont du générateur de labels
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
│   ├── evaluate.py                   score et provenance d'un essai sur le fold 0
│   ├── metrics.py                    scores du graphe (tolérance en mètres), des masques et de la topologie
│   └── smoke.py                      overlays PNG, stats des labels, débit du DataLoader
├── tests/                       tests CPU sur le jeu synthétique (pytest)
├── sbatch/                      jobs SLURM du cluster interne (1 nœud × 3 A40)
│   ├── smoke.slurm                   contrôle des données sur un nœud (CPU)
│   ├── check_frozen.sh                vérification des fichiers d'évaluation et des labels
│   ├── common.sh                     commun : env conda, index, copie sur le NVMe, run_ddp (srun + NCCL)
│   ├── stage_data.sh                 copie NVMe sur un nœud, testable sans SLURM
│   ├── setup_env.sh                  env conda des jobs (une fois, puis après chaque changement de uv.lock)
│   ├── submit.sh                     copie du code sur le store puis sbatch (les jobs ne lisent pas /home)
│   └── requirements.txt              versions et hashes de uv.lock pour l'env conda (généré par pre-commit)
├── third_party/sam_road/        submodule htcr/sam_road (MIT), figé, jamais modifié
├── docs/                        audit de SAM-Road++, anciennes feuilles de route
└── README.md, ROADMAP.md, LICENSE, CITATION.cff
```

Les données, les poids et les résultats locaux sont ignorés par Git dans `data/`,
`checkpoints/` et `outputs/`.

## Score d'un essai

L'adaptateur fournit à [`edgerunner.evaluate`](src/edgerunner/evaluate.py) les probabilités des
masques et le graphe prédits à partir des images. Le score de topologie interroge ensuite les
paires BD TOPO. Le fold 0 et la tolérance de 5 m sont fixes. Le fichier `metrics.json` associe
les scores au commit, à la configuration d'entraînement, au nombre de pas et aux empreintes des
index et des patches de validation.

Depuis le checkout de référence, `sbatch/check_frozen.sh <essai> <base>` compare les deux commits
aux chemins déclarés dans `frozen.txt`.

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
| `just index <cog_dir> <out>` | index des COG avec les folds de road_graph_extractor |
| `just cluster smoke [clé=valeur…]` | `sbatch/submit.sh` : copie du code sur le store, puis job SLURM (§ Cluster) |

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
Journal SLURM : `logs/<job>_<id>.out` du clone, lien vers le `logs/` de la copie.

`common.sh` fournit aussi `run_ddp` (un rang par GPU via `srun`, NCCL en TCP sur `bond0` : certains
nœuds exposent un faux périphérique InfiniBand) pour les futurs jobs d'entraînement.

Les pièges déjà rencontrés sur ce cluster sont décrits dans l'ancienne feuille de route
(§6 Pièges connus, §7 Journal).

## Tests

`just unit` lance les tests de calculs sur de petits tableaux, sans générer de dataset : grille et
tirage des fenêtres, restauration du RNG NumPy, visibilité des paires, miroir des points, collate,
augmentation de couleur, métriques. Un test d'import vérifie que ces modules, ainsi que
`raster.py`, fonctionnent sans le sous-module SAM-Road et sans charger Lightning.

`just test` couvre aussi les intégrations : labels via l'adaptateur amont, petits rasters
(en mémoire et fichiers temporaires), GeoParquet synthétique, DataLoader multi-workers, config,
scripts de copie NVMe et de soumission avec `rsync` et `sbatch` simulés.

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
- Pas de modèle sur cette branche : SAM-Road++ n'a pas de licence déclarée ni de configuration
  d'entraînement publiée (voir l'audit).

## Licences et citation

| Élément | Licence |
| --- | --- |
| EdgeRunner (ce dépôt hors `third_party/`) | MIT ([LICENSE](LICENSE)) |
| `third_party/sam_road` (htcr) | MIT |
| `third_party/sam_road/sam` (fork de Segment Anything) | Apache-2.0 |
| Poids SAM ViT-B (`sam_vit_b_01ec64.pth`, Meta) | Apache-2.0 |
| SAM-Road++ (earth-insights/samroadplus) | **aucune déclarée** : pas intégré (audit) |

Pour citer : [CITATION.cff](CITATION.cff) (bouton « Cite this repository » sur GitHub), qui
référence aussi les papiers SAM-Road, SAM-Road++ et Segment Anything.
