# TODO: QUESTIONS COMPREHENSIONS
"""
Liste de questions me permettant de mieux comprendre le code. Ce que je voudrais c'est avoir un maximum de réponse à mes questions.

"""

> Réponses rédigées le 2026-12-23 par Claude Code d'après `main` (3a1edf0), qui contient la
> branche `research` depuis la PR #53. Ce poste n'a pas accès au store ni à Slurm : ce qui
> demande le cluster est donné sous forme de commandes à lancer sur le nœud de connexion.

### DATA

- 1. Quel est le volume total de données sur lequel est fait les entrainements ? 

  **Réponse.**
  - **Jeu complet** ([README](README.md), « Données attendues ») : 259 dalles BD ORTHO RVB à
    0,20 m de 5 km × 5 km, soit 54 zones et 37 296 fenêtres d'évaluation de 2 048 px. C'est le
    dernier comptage documenté, du 2026-10-29.
    - Bretagne : 40 zones de 5 dalles. Le fold `test` compte 20 dalles, une zone par
      département. Les folds `0` à `4` comptent chacun 29 à 39 dalles ; le fold 0 en a 36.
    - `ext_test` : 69 dalles annotées, dans 14 départements hors Bretagne.
  - **Données d'entraînement** : les folds 1 à 4, soit environ 135 dalles, environ 3 400 km²
    ([archive SAM-Road, CP8](docs/archive/ROADMAP_SAM-Road.md)).
  - **Ce qu'un run voit réellement.** Un run fait 20 000 pas × 4 patches par GPU × 3 GPU, soit
    240 000 patches de 1 024 px à 0,4 m. Un patch couvre 410 m de côté, donc 0,168 km². Le tout
    représente environ 40 000 km² tirés, soit environ 12 passages sur les folds 1 à 4.
    - Chaque patch subit une rotation de 90° et un miroir aléatoires.
    - La dalle est tirée au prorata de sa part de pixels valides. Une fenêtre à moins de 50 %
      de pixels valides est refusée ([sampling.py](src/edgerunner/data/sampling.py)).
  - **Évaluation** : 1 000 patches fixes du fold 0 (`val_max_patches`, graine 42 de
    [data.yaml](configs/data.yaml)). Ils couvrent environ 168 km², soit environ 19 % des
    900 km² du fold 0.
  - **Inconnu depuis ce poste** : le volume sur disque, et l'éventuel ajout d'anciens millésimes
    depuis octobre. Le code gère ces millésimes ; l'index est resté identique dans tous les runs
    récents. Sur le nœud de connexion :

    ```bash
    du -sh $DS/cog $DS/bdtopo/bretagne $DS/bdtopo/annot_depts
    python -c "import pandas as pd; t = pd.read_parquet('$DS/runs/11207/index/tiles.parquet'); \
      print(t.groupby('fold').agg(dalles=('tile_id', 'size'), zones=('zone_id', 'nunique')))"
    ```

    Le journal de chaque job indique aussi `copying N COGs per node` et `X of COGs in Y s`.

- 2. Sur quels folds les entrainements sont fait et sur quel fold le test fait aka sur quel fold les métriques sont calculés pour un run ? 

  **Réponse.**
  - **Entraînement** : folds `1` à `4` (`data.train_folds` de [data.yaml](configs/data.yaml)).
    Le job de debug n'entraîne que sur le fold 1.
  - **Score d'un run** : fold `0`, sur les 1 000 patches fixes. Le fold, la tolérance de 5 m et
    le seuil de 0,5 sont écrits en dur dans le code figé
    ([evaluate.py:26-28](src/edgerunner/evaluate.py#L26-L28)).
    - `edgerunner.validate` score `last.ckpt` après exactement `steps` pas et écrit
      `metrics.json`.
    - Pendant l'entraînement, une validation tourne tous les 2 000 pas, elle aussi sur le
      fold 0. Elle ne sert qu'aux courbes TensorBoard : aucun checkpoint n'est choisi sur elle.
  - **Folds réservés** : `test` et `ext_test` ne servent jamais dans la boucle. Ils sont gardés
    pour le bilan final ([CLAUDE.md](CLAUDE.md)).
  - **Point faible connu.** La config d'un essai peut écraser `data.train_folds`, et donc
    entraîner sur le fold 0. Seul [program.md](program.md) l'interdit : voir CODEBASES 3.

- 3. Est-ce que les données sont toutes bien copiées ? D'où on été prises les données et sont-elles encore intactes ? 

  **Réponse.**
  - **Provenance.** Tout vient du projet road_graph_extractor, sur le store
    `$DS = /mnt/stores/store-DAI/pocs/datasets/road_graph_extractor`. EdgeRunner n'en lit que
    les fichiers :
    - `cog/<dept>/<dalle>.tif` : COG BD ORTHO RVB à 0,20 m ;
    - `bdtopo/<région>/troncon/` : tronçons BD TOPO en GeoParquet, partitionnés par
      département. Seuls les exports `bretagne` et `annot_depts` sont utilisés ;
    - `checkpoints/sam_vit_b_01ec64.pth` : les poids SAM ViT-B publiés par Meta.
  - **Copie.** À chaque job, [stage_data.sh](sbatch/stage_data.sh) copie ces fichiers du store
    vers le NVMe du nœud : les COG des folds 0 à 4, les deux régions BD TOPO et le checkpoint.
    - Il utilise `rsync -a` en 8 flux. La copie est incrémentale : `rsync` compare taille et
      date, sans somme de contrôle.
    - Un `rsync` en échec fait échouer le job.
    - Depuis la PR #48, seules les régions `bretagne` et `annot_depts` sont copiées. Avant, un
      export écrasait l'autre : les runs SAM-Road 7109, 7110, 9227 et 9281 ont perdu environ
      1 100 tronçons par fold, et leurs scores ne servent pas de référence.
  - **Ce qui est vérifié à chaque run**, dans `metrics.json` :
    - `tiles_sha256` et `windows_sha256` de l'index, comparés à
      [configs/index.sha256](configs/index.sha256) (`index_matches_reference`, depuis la PR #32) ;
    - `bdtopo_sha256` : l'empreinte de toute la BD TOPO copiée ;
    - `patches_sha256` : l'empreinte de la liste des patches d'évaluation.
  - **Constat sur les 7 runs de la phase 1 et de la vague 001** (11207, 11209, 11210, 11211,
    11230, 11233 et 11234, copiés dans `wiki/references/`) :
    - leurs empreintes d'index, de BD TOPO et de patches sont identiques ;
    - celles de l'index sont égales à la référence.

    Les sept runs ont donc vu le même index, la même BD TOPO et les mêmes patches d'éval. Le
    champ `index_matches_reference` manque dans leur `metrics.json`, car le commit 0bc9936
    précède la PR #32. La comparaison a été faite à la main.
  - **Ce qui n'est pas vérifié : les pixels des COG.** L'empreinte de l'index dépend de la
    liste des dalles, de leurs dimensions et d'une part de pixels valides lue sur un aperçu au
    1/32. Une dalle manquante ou redimensionnée est donc détectée, mais pas une corruption à
    pleine résolution. Aucune empreinte de référence des COG n'existe.
    - Proposition : écrire une fois `cd $DS/cog && sha256sum */*.tif > $DS/cog.sha256`.
    - Puis contrôler une copie NVMe avec `cd $NVME/cog && sha256sum -c $DS/cog.sha256`, ou
      avec `rsync -anc $DS/cog/ $NVME/cog/`. C'est coûteux : il faut relire tous les COG.
  - **`$DS/index` n'a jamais été rempli** : chaque job reconstruit l'index dans son dossier, à
    l'octet près identique. Copier `$DS/runs/11207/index` dans `$DS/index` économiserait cette
    étape.

- 4. Comment est faites la cross validation ? Est-ce que l'on pourrait améliorer le process existants ? 

  **Réponse.**
  - **Ce qui est fait : une seule partition fixe, sans validation croisée.** Les folds sont
    construits par blocs géographiques ([index.py](src/edgerunner/data/index.py)) :
    - une zone est un groupe de dalles de 5 km voisines, en croix de 5 dalles au plus. Les
      centres des zones sont espacés d'au moins 20 km ;
    - dans chaque département, après un mélange à graine fixe, la première zone va au fold
      `test`, les autres aux folds `0` à `4` à tour de rôle ;
    - les millésimes d'une même dalle restent dans le même fold.

    Une seule rotation sert : entraînement sur les folds 1 à 4, validation sur le fold 0.
    `common.sh` sait lancer un tableau de jobs (un dossier par fold), mais aucun job actuel ne
    l'utilise.
  - **Limites :**
    1. Avec un seul fold de validation, la boucle finit par s'ajuster au fold 0 à force de
       vagues : c'est un biais de sélection. Le seuil de bruit ne couvre que les graines
       d'entraînement, pas le choix des patches.
    2. La représentativité du fold 0 n'est pas contrôlée : part urbaine, littoral, densité de
       routes. De plus, `valid_frac` compte la mer comme image valide, d'où des patches côtiers
       sans route.
    3. Aucun test ne mesure la distance minimale entre dalles de folds différents. L'espacement
       de 20 km vient de la construction, pas d'une vérification.
    4. Le score est agrégé sur les 1 000 patches, sans détail par patch. On ne peut donc pas
       calculer d'intervalle de confiance sur l'écart entre un essai et le témoin.
  - **Améliorations, de la moins à la plus coûteuse :**
    1. Un test qui lit `tiles.parquet` et vérifie la distance minimale entre dalles de folds
       différents.
    2. Un script descriptif qui compare le fold 0 aux folds 1 à 4 : densité de routes, part de
       mer, part urbaine.
    3. Des comptes TP/FP/FN par patch dans `metrics.json`, pour un bootstrap apparié sur les
       mêmes patches (essai contre témoin). Il complète le seuil de bruit entre graines.
       `evaluate.py` est figé : c'est à vous de le modifier.
    4. Confirmer un gain retenu sur une autre rotation (entraînement 0, 2, 3, 4 ; validation 1)
       en plus de la graine 43 déjà prévue par `program.md`. Cela détecte un ajustement au
       fold 0, pour environ 5 h sur 3 A40 par confirmation.
    5. Une validation croisée complète sur 5 folds de la meilleure branche, de temps en temps.
       Ne toucher à `test` et `ext_test` qu'au bilan final.


### OUTPUTS

- 1. Où sont les fichiers de sorties comme le ckpt, les métriques etc ? 

  **Réponse.**

  | Quoi | Où |
  | --- | --- |
  | Run d'essai sur le cluster ([trial.slurm](sbatch/trial.slurm)) | `$DS/runs/<job_id>/` |
  | Rapport visuel d'un run (PR #55) | `$DS/runs/<job_id>/report/` : `report.html`, `report.json`, `patches.csv`, `predictions.gpkg`, `figures/` |
  | Run de debug | `$DS/runs/debug_<job>/`, avec `debug.json` (temps par pas, mémoire GPU) |
  | Smoke | `$OUT/smoke` sur le cluster, `outputs/smoke` en local : overlays PNG des labels |
  | Journaux Slurm | `logs/<nom>_<job_id>.out` de la copie du code sur le store (`/mnt/stores/store-DAI/tmp/speillet/EdgeRunner/logs`), en lien dans `logs/` du clone |
  | Archives d'essai | `$DS/trials/…`, par exemple `$DS/trials/ar-001-optim/adam-sans-decay-s42` ; plan de `calibrate.py` dans `$DS/trials/<calib>/plan.tsv` |
  | Registre des essais | [results.tsv](results.tsv), versionné : job, commit, empreinte de config, pas, état, code de sortie, graph F1 |
  | États des vagues | `.waves/<NNN>.tsv`, ignoré par git |
  | Copies des métriques citées | `wiki/references/<job_id>.json` |
  | Runs locaux | `outputs/` (ignoré par git), par exemple `outputs/run/` |
  | ClearML (si configuré) | projet `road_extraction/EdgeRunner/SAMRoadPP/trials`, tâche `trial_<job>_<commit>` |

  Contenu du dossier `$DS/runs/<job_id>/` d'un essai :
  - `trial/` : le code extrait, `train.yaml` et `manifest.json` ;
  - `index/` : l'index reconstruit ;
  - `config.yaml` : la config résolue ;
  - `tb/` : les journaux TensorBoard ;
  - `last.ckpt` : les poids après exactement `steps` pas, environ 1 Go ;
  - `train.json` : le résumé, avec les reprises éventuelles ;
  - `metrics.json` : les scores et leur provenance ;
  - `clearml.json`, si ClearML est configuré.

  Les checkpoints intermédiaires (`ckpt/last.ckpt` toutes les 30 min, `hpc_ckpt_<n>.ckpt` avant
  une remise en file) sont supprimés une fois `last.ckpt` écrit
  ([train.py:240-244](src/edgerunner/train.py#L240-L244)).

- 2. Est-ce que le wiki est bien implémenté ? Si oui comment celui-ci est retransmis à l'agent orchestrateur ou remis dans la codebase afin d'être réutilisable ? 

  **Réponse.**
  - **Oui, la structure est en place** :
    - un bundle OKF v0.3 dans `wiki/` : index, journal, expériences, constats, techniques,
      fiches de lecture, copies des mesures ;
    - la skill [wiki-okf](.claude/skills/wiki-okf/SKILL.md), avec ses règles, quatre gabarits et
      `check_wiki.py`, qui vérifie les conventions que le validateur OKF ne couvre pas.
  - **État du contenu :**
    - depuis la fusion de `research` dans `main` (PR #53, 2026-12-23), les deux branches ont le
      même wiki ;
    - il contient 6 fiches de lecture, 5 expériences, 2 constats, 4 techniques et
      9 fichiers de mesures ;
    - les 5 expériences sont les deux pilotes sur RTX A2000, la référence A40
      (`000-1-reference-a40.md`) et la vague 001 (`001-1-lr-constant.md`,
      `001-2-adam-sans-decay.md`) ;
    - le journal va jusqu'au 2026-12-23. La PR #51, sur les changements de protocole, est
      fusionnée.
  - **Transmission à l'agent orchestrateur.** Il n'y a ni injection automatique, ni RAG, ni
    hook : ce sont des fichiers, lus parce qu'une consigne le demande.
    - Lecture, à l'étape 1 de [autoresearch](.claude/skills/autoresearch/SKILL.md) : d'abord
      `program.md`, puis le wiki selon « Lire avant de proposer » de wiki-okf. L'agent lit
      `index.md`, puis les index des techniques et des constats, puis les pages proches de ses
      hypothèses. Il écarte les techniques `deprecated` et traite les constats en confiance
      `low` comme de simples pistes.
    - Chaque appel `claude -p` de [autoresearch_loop.sh](sbatch/autoresearch_loop.sh) traite une
      vague et repart d'un contexte vide. La mémoire entre vagues tient donc au wiki, à
      `results.tsv`, à `program.md` et à git (branches `ar/*`).
    - Écriture, à l'étape 9 : l'agent met à jour les mesures, les expériences, les techniques,
      les constats, les index et le journal, lance `check_wiki.py`, puis commite `results.tsv`
      et `wiki/` (« vague NNN ») sur `research`.
  - **Retour dans la base de code.** Il passe uniquement par vous : la skill interdit de pousser
    ou de fusionner dans `main`.
    - Chaque matin : lire `wiki/log.md`, ajuster `program.md` et renseigner `verified` sur les
      constats relus.
    - Puis fusionner `research` dans `main`.

    [CLAUDE.md](CLAUDE.md) ne mentionne pas le wiki : une session interactive qui ne passe pas
    par les skills ne le lira pas d'elle-même.
  - **Points faibles :**
    1. Le wiki de `main` dépend de la fusion de `research` dans `main`, faite par vous. Elle a
       eu lieu le 2026-12-23 (PR #53) et sera à refaire après chaque vague relue.
    2. Rien n'oblige à mettre le wiki à jour. `autoresearch_loop.sh` ne le vérifie pas, et
       `check_wiki.py` ne contrôle que la forme. Un contrôle simple pourrait exiger que chaque
       job de `results.tsv` soit cité dans `wiki/references/` ou dans `log.md`.

- 3. Est-ce que j'ai un code de visualisation permettant de bien voir à quoi ressembnlent les prédictions faites par le modèles pour la détections de route ?

  **Réponse.** Sur `main`, en partie seulement : les masques prédits sont visibles, pas le
  graphe prédit. La PR #55 ajoute le graphe prédit.
  - **Sur `main` :**
    - **TensorBoard**, image `val/masks` à chaque validation, tous les 2 000 pas. Chaque ligne
      montre l'image, les keypoints réels, la route réelle, les keypoints prédits et la route
      prédite ([samroadpp.py:304-322](src/edgerunner/models/samroadpp.py#L304-L322)). L'image
      `train/augmented` montre les patches après augmentation. Commande :
      `tensorboard --logdir $DS/runs/<job_id>/tb`.
    - **`just smoke`** : overlays PNG des labels (route en rouge, keypoints en vert, points
      tirés en jaune, paires connectées en blanc). Aucune prédiction n'y figure.
  - **Ajouté par la PR #55, à relire avant fusion : le graphe prédit face à la BD TOPO.** Le
    rapport de la branche `SAM-Road` est porté sur SAM-Road++ dans `src/edgerunner/report.py`.
    Sur le cluster : `just cluster report $DS/runs/<job_id>`, qui tourne sur 1 A40 et écrit
    dans `$DS/runs/<job_id>/report/`.
    - **`report.html`** donne une figure par patch, pour les pires, des typiques et les
      meilleurs :
      - le graphe prédit, en vert s'il est à moins de 5 m de la BD TOPO, en rouge sinon ;
      - la BD TOPO manquée en bleu, la BD TOPO retrouvée en blanc ;
      - les nœuds en jaune ;
      - la probabilité de route, avec les carrefours.

      La page ajoute les courbes précision-rappel, l'histogramme du F1 par patch et les courbes
      d'entraînement.
    - **Les autres fichiers :** `predictions.gpkg` se lit dans QGIS sur l'orthophoto, et
      `patches.csv` donne une ligne par patch.
    - **Mêmes scores que le score officiel.** Le rapport lit par défaut les patches de
      `metrics.json` et compte comme `edgerunner.evaluate` : ses scores sont ceux de
      `metrics.json`. Il n'écrit jamais de `metrics.json`.

### CODEBASES

- 1. Est-ce que le code est prêt pour lancer des trainings ?

  **Réponse.**
  - **Oui pour entraîner et scorer.** Sept runs de 20 000 pas ont abouti sur le cluster les
    22 et 23 décembre. Les 5 graines de la référence donnent un graph F1 de 0,813 à 0,816.
    - Rythme : 0,83 s par pas, donc environ 4,6 h d'entraînement plus 17 à 24 min de copie des
      données. Cela tient dans les 6 h d'un job.
    - La reprise après une remise en file existe (PR #49). Les empreintes des données sont
      dans `metrics.json`.
    - Commandes : `bash sbatch/submit.sh trial <archive>` pour un essai, et
      [calibrate.py](sbatch/calibrate.py) pour une série de graines ou de variantes.
  - **Pas encore pour la boucle autonome.** [program.md](program.md) dit « la boucle ne démarre
    pas encore ».
    - Il manque le plafond d'heures GPU par nuit, à fixer avec les administrateurs.
    - Deux questions ouvertes de la ROADMAP restent sans réponse : le nœud de connexion
      tolère-t-il un processus long, et a-t-il accès à Internet ?
  - **Points de vigilance :**
    - le job 11208 a échoué (code 137, panne de GPU selon le journal du wiki) et a été relancé
      sous le numéro 11230. La remise en file automatique couvre la limite de temps, pas une
      panne ;
    - une vague de 3 essais à 20 000 pas coûte environ 45 h·GPU (3 jobs × 3 A40 × 5 h).

- 2. Est-ce que la roadmap d'implémentation est finie ? Si non, quelles sont les parties de la roadmap restantes ? 

  **Réponse.** Non. La section « État au 2026-12-21 » de [ROADMAP.md](ROADMAP.md) est en
  retard : elle dit encore que le job normal reste à lancer.

  | Phase | État au 2026-12-23 | Reste à faire |
  | --- | --- | --- |
  | 0 : repo et cluster | Fait pour l'essentiel : les jobs d'essai tournent, le rejet d'un commit figé est vérifié | Étapes 1 et 2 : accord des administrateurs, et Claude Code installé sur le nœud de connexion |
  | 1 : référence et budget | Valeurs fixées dans `program.md` : budget de 20 000 pas, graph F1 de référence 0,8148, seuil de bruit 0,0035 | Le budget retenu est un entraînement complet, sans budget court : l'étape 4 (vérifier le substitut) devient sans objet. La reproduction d'un score publié sur Global-Scale n'est pas faite (question ouverte) |
  | 2 : wiki OKF | Fait, alimenté jusqu'à la vague 001, sur `main` depuis la PR #53 | Fusionner `research` dans `main` après chaque vague relue |
  | 3 : skills | Écrites (autoresearch, slurm-trial, wiki-okf) | Critère de fin non atteint : aucune vague complète jouée par `/autoresearch` sans intervention. La vague 001 a été montée à la main, en archives de config, sans branche `ar/` |
  | 4 : boucle sur Slurm | Commencée : vague 001 de 2 essais plus le témoin, relue | Plafond d'heures GPU, boucle de nuit, lint du wiki toutes les 3 à 5 vagues |
  | 5 : submitit | Prévue plus tard | Tout |

  Il faut aussi mettre à jour l'état de la ROADMAP et les parties du README qui décrivent encore
  la phase 1 comme à venir.

- 3. Est-ce que je devrais remettre des modules ou des répertoires en mode frozen pour les prochaines expériementations afin d'éviter des drifts ? 

  **Réponse.**
  - **Ce qui est figé aujourd'hui.** [frozen.txt](frozen.txt) liste 24 chemins :
    - le calcul du score : `evaluate.py`, `metrics.py` ;
    - la chaîne de données : `labels.py`, `roads.py`, `raster.py`, `sampling.py`, `dataset.py`,
      `batch.py`, `transforms.py`, `index.py` ;
    - `configs/data.yaml` et `configs/index.sha256` ;
    - SAM-Road : `_sam_road.py` et `third_party/sam_road` ;
    - les dépendances : `uv.lock`, `requirements.txt` ;
    - les outils de la boucle (`check_frozen.sh`, `wait_wave.sh`, `trial_snapshot.py`,
      `trial_results.py`) et `.claude/settings.json`.

    Chaque chemin a sa règle de refus active dans `.claude/settings.json` : il n'y a rien à
    « remettre ». `check_frozen.sh` contrôle aussi ces chemins avant chaque archive et chaque
    fusion.
  - **Ce qui n'est pas figé et peut créer une dérive, par priorité :**
    1. **`src/edgerunner/validate.py`.** Le job lance la copie de l'essai : celle-ci pourrait
       passer à l'évaluation figée un autre nombre de patches, une autre `gsd` ou un autre
       `patch_size`. **À figer**, ou faire lancer par `trial.slurm` la copie de référence.
    2. **Les clés de protocole dans `configs/train.yaml`** : `gsd`, `patch_size`,
       `data.train_folds` (le fold 0 peut y entrer) et `infer` (seuils, NMS). Seul
       `program.md` les interdit. La vraie parade est un contrôle dans
       `trial_results.py collect` : comparer `gsd`, `patch_size` et `patches_sha256` à la
       référence, et refuser le fold 0 à l'entraînement. Ce fichier est figé : c'est à vous de
       le modifier.
    3. **L'infrastructure lancée depuis le checkout de référence** : `sbatch/trial.slurm`,
       `common.sh`, `stage_data.sh` et `submit.sh`. Un essai fusionné sur `research` qui les
       modifie change tous les runs suivants, par exemple la copie de la BD TOPO, sans que
       `check_frozen.sh` le voie. **À figer.**
    4. **Les règles de la boucle** : `program.md`, `.claude/skills/**`,
       `sbatch/autoresearch_loop.sh` et `CLAUDE.md`. L'agent pourrait réécrire ses propres
       règles, y compris le seuil de bruit. **À figer**, en laissant `wiki/` modifiable.
    5. **`src/edgerunner/models/inference.py`**, qui construit le graphe scoré. Le modifier est
       une recherche légitime, mais aussi un levier facile pour gagner des points. Le laisser
       modifiable, mais le surveiller dans les revues.
  - **Ne pas figer** : `models/`, les pertes, `data/augment.py` et `configs/train.yaml`. C'est
    la zone de recherche.
  - **Procédure.** Ajouter un chemin demande trois choses : l'ajouter à `frozen.txt`, ajouter
    sa règle de refus dans `.claude/settings.json`, et garder le test
    `test_claude_settings_protect_every_frozen_path` au vert. `frozen.txt` et
    `settings.json` sont eux-mêmes figés : c'est vous qui devez faire la modification.

- 4. Quelles parties du code de SAM-Rod est reprie? 

  **Réponse.** SAM-Road (htcr/sam_road, licence MIT) est un sous-module figé,
  `third_party/sam_road`, au commit 04b67c5. Il n'est jamais modifié : EdgeRunner l'importe.
  - [_sam_road.py](src/edgerunner/_sam_road.py) et
    [models/upstream.py](src/edgerunner/models/upstream.py) l'ajoutent en fin de `sys.path` et
    chargent son `dataset.py` et son `model.py` sous des noms à part.
  - `wandb` y est remplacé par un module vide, et `vitdet` n'est pas importé.

  | Élément de SAM-Road | Ce qu'EdgeRunner en fait |
  | --- | --- |
  | `SAMRoad`, le LightningModule | Sous-classé par `SAMRoadPP` ([samroadpp.py](src/edgerunner/models/samroadpp.py)) |
  | Encodeur SAM ViT-B (`ImageEncoderViT`) et chargement des poids SA-1B (`sam_vit_b_01ec64.pth`) | Hérités tels quels |
  | Décodeur léger de masques (`map_decoder`), `BilinearSampler`, normalisation des pixels | Hérités. Le décodeur SAM et le mode sans SAM sont refusés |
  | Pertes BCE, métriques IoU et F1 de topologie, groupes de paramètres de l'optimiseur | Réutilisés. L'Adam et le MultiStepLR d'origine sont remplacés |
  | `TopoNet`, le classifieur des paires de nœuds | Remplacé par `TopoNetPP`, réécrit avec les mêmes dimensions ([topology.py](src/edgerunner/models/topology.py)) |
  | `GraphLabelGenerator`, générateur des cibles topologiques | Sous-classé par `WindowGraphLabeler` ([labels.py](src/edgerunner/data/labels.py), figé). Son `__init__` est réécrit avec des rayons en mètres ; `sample_patch` est repris tel quel (tirage des points, BFS, bruit de 1 px) |
  | `graph_utils.py` : igraph, croisements, subdivision, NMS | Utilisé tel quel, pour les labels et pour l'extraction du graphe |
  | Extraction du graphe à l'inférence (`inferencer.py`, `graph_extraction.py`) | Réécrite dans [models/inference.py](src/edgerunner/models/inference.py), avec le `nms_points` de l'amont |

  **Non utilisé :**
  - les scripts `train.py`, `inferencer.py`, `test.py`, `triage.py`, `utils.py` et `vitdet.py` ;
  - `SatMapDataset` ;
  - les configs YAML : seuls les noms de clés sont repris ;
  - les scripts CityScale et SpaceNet, dont les métriques APLS et TOPO ;
  - LoRA et le décodeur SAM ;
  - le dossier `segment-anything-road`, qui est vide.

  Le commit des sous-modules est archivé avec chaque essai et enregistré dans la provenance du
  run.

- 5. Quel partie de SAM-Road++ a été reprise dans cette codebase ? Quelles parties ont été modifiées et peuvent être susceptible de modifier le comportement du modèle d'origine ? 

  **Réponse.** Aucun code des auteurs de SAM-Road++ n'est repris, car leur dépôt n'a pas de
  licence. Les deux apports du papier sont réécrits d'après le texte, sur la base de SAM-Road.
  Les écarts sont listés en tête de
  [samroadpp.py](src/edgerunner/models/samroadpp.py#L13-L27) et dans
  [l'audit](docs/audit_phase1.md), §3.

  | Composant | Où | Écart avec le papier ou le code des auteurs | Effet possible |
  | --- | --- | --- | --- |
  | Rééchantillonnage guidé par les nœuds (§4.2) | `topology.py:21-47` | Rayon de 8 m (20 px à 0,4 m), comme le papier (8 px à 1 m/px) ; le code des auteurs met 2 px en dur. Score = keypoint + route, comme leur code (le papier dit masque route). Aucun nœud déplacé sur un pixel sans image | Déplacements bien plus grands que chez les auteurs, dès le pas 0, sur des masques encore bruités. Le wiki y voit une cause possible des échecs au budget court |
  | Ligne prolongée (§4.3) | `topology.py:50-94` | Réglages conformes : 8 m, largeur 3 m, n = 15, m = 20. Les masques sont lus **sans gradient** | La perte de topologie n'entraîne plus le décodeur de masques par cette voie |
  | Classifieur de paires | `topology.py:97-130` | Décalage entre les nœuds exprimé en rayons de voisinage, pas en pixels | Indépendant de la GSD, mais la variante « sans apports » du pilote n'est pas exactement SAM-Road |
  | Optimiseur | `samroadpp.py:326-346`, `schedule.py`, `train.yaml` | AdamW avec un weight decay de 0,05, montée sur 3 % des pas, puis cosinus jusqu'à 1 %. Le papier utilise un Adam à LR constant, les auteurs un AdamW à weight decay de 0,1 | **Le seul écart mesuré.** Pilote : 0,072 avec l'optimiseur du papier contre 0,403. Vague 001 : LR constant seul à 0,7665 contre 0,8159 au témoin |
  | Extraction du graphe (§4.4) | `inference.py:60-99` | Seuils fixés à 0,5 : le papier les règle sur la validation, ce qui reviendrait ici à les régler sur le fold noté. L'amont utilise 0,248 et 0,364 pour CityScale. Une arête est gardée si la **moyenne de ses deux sens** dépasse 0,5, alors que l'amont la garde dès qu'**un** sens dépasse le seuil | Graphe plus prudent, au détriment du rappel |
  | Inférence | `inference.py:129-149` | Prédiction patch par patch (1 024 px), sans recouvrement ni fusion, alors que l'amont fusionne des fenêtres glissantes. Le protocole d'éval est figé | Effets de bord ; scores non comparables à ceux de l'article |
  | Labels (figés) | `labels.py` | Bruit de 1 px de SAM-Road conservé (les auteurs le retirent) ; paires tirées dans un rayon de 64 m | Faible à moyen |
  | Ajouts d'EdgeRunner | `data.yaml`, `samroadpp.py` | Couleur, flou et miroir en augmentation, bf16, batch de 12 (3 × 4), nombre de pas fixe, pixels sans image exclus des pertes | Moyen |

  **Non implémenté :** Global-Scale, le réglage des seuils et les métriques APLS et TOPO de
  l'article.

  **Écarts les plus susceptibles de changer le comportement, par ordre décroissant :**
  1. **L'optimiseur.** C'est le seul écart mesuré.
  2. **Les seuils de 0,5 et la règle de la moyenne des deux sens.** Ils agissent directement
     sur le graphe noté. Sur le témoin 11207, la précision du graphe est de 0,924 et son rappel
     de 0,730. Le rappel des keypoints n'est que de 0,071. Cela concorde avec des seuils
     prudents, mais ce n'est qu'une hypothèse non testée.
     - `program.md` interdit de régler `infer`, pour ne pas s'ajuster au fold 0.
     - Les régler sur une partie des folds d'entraînement mise de côté serait une piste
       légitime, à décider par vous.
  3. **Le rayon de rééchantillonnage de 8 m, actif dès le début.**
  4. **Le décalage normalisé et les masques lus sans gradient.**
  5. **L'inférence sans fusion des patches.**
  6. **Les augmentations et la taille du batch.**

  **À vérifier :**
  - Le docstring de `inference.py` attribue la règle de la moyenne au §4.4 de l'article, ce que
    l'agent n'a pas pu confirmer dans le texte. Cette règle vient de la branche `SAM-Road`.
  - Le docstring de `samroadpp.py` dit que les embeddings de position sont redimensionnés. À
    1 024 px, ils ne le sont pas : c'est sans effet sur le comportement.

- 6. Est-ce que le wiki est bien implémenté pour chaque run en donnant un maximum d'information sur les changements apportés par rapport aux runs précédents ? 

  **Réponse.** Pas pour chaque run : c'est voulu, mais avec des manques.
  - **Ce qui est consigné, par règle de [wiki-okf](.claude/skills/wiki-okf/SKILL.md) :**
    - une page `Experiment` seulement pour le meilleur essai d'une vague, pour un essai qui
      s'écarte du témoin de plus que le seuil, ou pour un échec instructif. Le témoin n'a pas
      de page ;
    - une ligne par vague dans `log.md` ;
    - une copie de `metrics.json` pour chaque essai cité.

    Les scores bruts de tous les runs sont dans `results.tsv`.
  - **Ce que donne une page d'essai**, par exemple
    [001-2-adam-sans-decay.md](wiki/experiments/001-2-adam-sans-decay.md) :
    - le tableau des clés modifiées, témoin contre essai ;
    - le commit, la graine, le nombre de pas et l'empreinte de la config ;
    - l'hypothèse ;
    - le graph F1, la précision, le rappel et l'AP route ;
    - l'écart au témoin et une lecture, avec un lien vers la page de la technique.

    Les pages `Technique` cumulent les essais d'une même idée d'une vague à l'autre
    (`x-ar-trials`, `x-ar-best-delta-graph-f1`).
  - **Manques :**
    1. La comparaison ne se fait qu'au témoin de la vague. Aucune page ne retrace la lignée
       « ce run = base X + changement Y » à travers les fusions : seul l'historique git de
       `research` la donne.
    2. Le différentiel de config ou de code est écrit à la main par l'agent, d'où un risque
       d'oubli ou d'erreur. Proposition : le générer à la préparation de l'archive (diff de
       config et `git diff --stat` par rapport à la base) et le copier dans
       `wiki/references/<job>.diff`.
    3. `results.tsv` n'a ni colonne de vague ni colonne d'hypothèse. Un run sans page ne se
       retrouve que par son empreinte de config. Son format est fixé par le code figé
       `trial_results.py`.
    4. Plusieurs informations ne sont pas reprises : `train.json` (reprises, durée), le temps
       par pas, la mémoire GPU, le nœud et les courbes de validation. Copier `train.json` à côté
       de `metrics.json` dans `wiki/references/` serait simple.
    5. Le gabarit d'expérience suppose une branche `ar/<NNN>-<k>`, alors que la vague 001 a été
       faite en archives de config, sans branche. Le gabarit gagnerait à prévoir ce cas.
