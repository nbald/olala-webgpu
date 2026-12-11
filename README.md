# Olala · Chat WebGPU

Cette application statique exécute les 36 couches d’Olala-v1.0-mini-7A1B dans le navigateur. Les fichiers du site peuvent être hébergés sur GitHub Pages. La SPA, le checkpoint Q4, le tokenizer et les quatre experts Q8 du profil livré sont distribués par le bucket OVHcloud `olala-demo` à Gravelines. Les révisions des poids sont figées. Le texte des messages, les identifiants de tokens et l’historique restent dans l’onglet. En mode à la demande, les plages d’experts demandées au serveur de poids peuvent dépendre du texte.

## Utiliser le chat

[Ouvrir la démo sur OVH](https://olala-demo.s3.gra.io.cloud.ovh.net/index.html) · [Ouvrir la démo sur cette machine](http://127.0.0.1:8793/). Utiliser un navigateur compatible WebGPU, sur HTTPS ou localhost. Sur ce ThinkPad, le GPU Intel a été vérifié dans Chromium avec Vulkan ainsi qu’avec le mode de compatibilité OpenGL ES. Si Chromium sur Linux ne propose aucun adaptateur, vérifier l’accélération graphique dans `chrome://settings/system` et les adaptateurs affichés sous **Dawn Info** dans `chrome://gpu`. Sur Android, Chrome 146 ou ultérieur peut également proposer le mode de compatibilité pour OpenGL ES 3.1.

- **Discuter immédiatement**. Envoyer un message lance le chargement du tokenizer, de la table d’embeddings et des projections fixes, soit environ 1,48 Go. Par défaut, les experts Q4 sont lus à la demande lorsqu’ils manquent dans les caches GPU, RAM et disque du navigateur.
- **Précharger le modèle**. Le premier bouton du panneau de droite enregistre le checkpoint Q4 et son tokenizer, soit **4 880 110 775 octets**, dans des fichiers du stockage privé du site (OPFS). Un worker écrit directement chaque bloc reçu à son offset. Une plage devient disponible après vérification de la réponse HTTP et écriture sur disque. Sur les navigateurs dépourvus de l’accès synchrone OPFS nécessaire, l’application conserve les poids dans IndexedDB. Le préchargement peut être mis en pause, repris après rechargement ou interrompu pour discuter. Il ne démarre pas le moteur GPU. Quand le préchargement est terminé, le chat Q4 peut relire n’importe quelle plage du modèle depuis l’appareil. Le site lui-même doit rester accessible pour ouvrir un nouvel onglet.
- **Supprimer les poids**. Le bouton affiche le volume à effacer et demande confirmation. Il supprime la copie complète ou partielle et le cache disque de streaming pour l’origine du site. Les réglages de l’interface sont mémorisés séparément. Les poids déjà chargés en RAM et sur le GPU sont libérés à la fermeture de l’onglet.
- **Lire la progression**. « Modèle sur l’appareil » compte les octets Q4 et tokenizer déjà enregistrés, y compris pendant le streaming, sur la taille complète du modèle. « Chargement » indique les octets préparés pour la phase en cours. « Reçu du réseau · session » cumule les octets de données effectivement reçus depuis l’ouverture de l’onglet, préchargement et nouvelles tentatives compris. « Lu sur l’appareil » comptabilise séparément les lectures des poids dans le stockage du navigateur. Pendant une réponse, la zone de saisie indique le téléchargement, la lecture du prompt puis le décodage.

Le streaming enregistre automatiquement chaque plage de poids sur l’appareil. Avec OPFS, le worker peut lire plusieurs tenseurs directement dans l’ordre attendu par le GPU et transférer le tampon au moteur. IndexedDB conserve un index des plages disponibles. Pour une ancienne copie, le bouton **Optimiser la copie locale** ou le premier message convertit progressivement les poids déjà présents, sans téléchargement. Chaque tuile migrée libère ses anciennes données après validation. L’application n’impose aucun plafond à ce cache disque. Une visite ultérieure réutilise aussi les parties communes entre deux plages différentes. « Précharger le modèle » complète les octets encore absents. L’effacement est disponible dans le panneau du modèle.

Pour conserver le modèle entier, prévoir environ 5 Go libres sur le volume du profil du navigateur. L’application demande le stockage persistant au premier envoi ou au préchargement. Le navigateur décide de la protection qu’il accorde à ces données et peut refuser l’écriture faute de place. Les morceaux validés sont alors conservés pour une reprise. La démo OVH, un site GitHub Pages et localhost ont chacun leur propre stockage dans le navigateur.

La source Q4 se règle dans **Paramètres → Source des poids Q4**. Le mode automatique mesure le délai de réponse et le débit des vraies lectures de Hugging Face et d’OVHcloud depuis l’appareil. Il tient compte des requêtes en cours pour choisir la source de chaque plage manquante. Le mode **Hugging Face et OVH** peut répartir une grande plage entre les deux. Les lectures locales conservent la priorité dans tous les modes. Le panneau du modèle affiche les octets reçus et les débits observés par hébergeur.

## Calibration au premier lancement

Le bouton **Démarrer la mesure** teste d’abord la RAM seule, puis le GPU seul, puis les deux ensemble. Le navigateur libère les allocations de chaque épreuve avant de passer à la suivante. Un worker écrit et relit des données en RAM. Le GPU exécute deux passes de calcul et renvoie le résultat de la vérification. La page surveille le délai entre les images et la dégradation des débits. Chaque palier en cours puis chaque résultat validé sont enregistrés dans le stockage local du site.

La cible par défaut est le modèle entier avec ses 32 768 tokens de contexte. Elle dépend du format du cache KV, des experts et du cache de préfixes sélectionnés. Le test GPU inclut les poids, les états du modèle et la mémoire de travail. Il vérifie aussi qu’une zone contiguë de la taille requise par le moteur peut être écrite et relue par un shader. Le test de RAM seule couvre le cas où les experts doivent être conservés côté hôte. Lorsque le GPU peut les accueillir, le test conjoint garde en RAM les données hôtes nécessaires au chargement et à l’inférence. Les plafonds manuels restent disponibles pour un essai ciblé. Un plafond GPU de zéro teste uniquement la RAM.

Sur un appareil à mémoire unifiée, les allocations RAM et GPU peuvent utiliser la même mémoire physique. **Appliquer au chat** s’appuie sur la paire effectivement validée ensemble. Quand le profil Q4 entier et son contexte tiennent, le chat peut conserver tous les experts sur le GPU. Si la mesure s’arrête avant la cible, le calibrateur propose des caches à la demande lorsque la paire validée le permet. Après une fermeture imprévue, le site présente le dernier palier confirmé et celui qui était en cours. Il attend une action avant de poursuivre. La mesure est accessible à nouveau dans **Budgets à la demande**.

Pour le Q4 et 32 768 tokens, le KV des sept couches d’attention occupe **2 688 Mio en FP32** ou **682,5 Mio en FP8**. Côté GPU, la cible calculée comprend en plus les poids résidents, les buffers de calcul, le pic de croissance du KV et le cache de préfixes sélectionné. Avec les 512 Mio de préfixes du préréglage ordinateur, cela représente **7 869 Mio en FP32** ou **5 720 Mio en FP8**. Le modèle utilise également la RAM hôte pour les embeddings, le tokenizer et le transfert des poids. [Calcul de la cible](model-memory.js)

## Budgets et options

Les deux sélecteurs **Cache GPU (VRAM)** et **Cache RAM** sont directement accessibles sous le panneau du modèle. Ils plafonnent les caches d’experts à la demande. Sur ordinateur, les valeurs par défaut utilisent l’indication approximative de RAM installée que certains navigateurs publient. Les sélecteurs permettent de les modifier pour cet appareil. Le choix est mémorisé pour les prochaines visites.

| RAM indiquée par le navigateur | Cache GPU | Cache RAM |
| --- | ---: | ---: |
| Téléphone ou tablette | 64 Mio | 128 Mio |
| Indisponible ou moins de 4 Gio | 128 Mio | 256 Mio |
| De 4 à moins de 8 Gio | 384 Mio | 768 Mio |
| 8 Gio et plus | 768 Mio | 1,5 Gio |

Sur mobile, **Conversation** et **Modèle et budgets** donnent accès au chat et aux réglages. Le réglage **Poids fixes → Couche par couche** est automatique sur téléphone et disponible aussi sur ordinateur. Dans ce mode, la table d’embeddings est conservée sur disque et ses lignes sont lues localement. Un tampon GPU partagé d’environ 33,4 Mio accueille une couche de poids fixes ou une tranche de la projection du vocabulaire. Chaque étape de génération relit ces poids, ce qui réduit la mémoire et peut ralentir le décodage. Le cache de préfixes mobile est réglé à 64 Mio par défaut.

Les jauges montrent la capacité utilisée et libre dans les caches d’experts. Le panneau indique les allocations GPU du chat et le pic des buffers d’assemblage en RAM. Le cache KV grandit avec le contexte. Les sept couches d’attention utilisent ensemble 84 Kio par token en FP32 ou environ 21,33 Kio en FP8 E4M3FN, avec une échelle FP32 pour les valeurs de chaque tête et position. À 32 768 tokens, le cache KV seul occupe respectivement 2,625 Gio et 682,5 Mio. Le réglage **Cache KV de l’attention** choisit le format, avec FP32 par défaut et FP8 en option sur mobile comme sur ordinateur. Le changement de format conserve le texte de la conversation et en recalcule le préfixe au prochain message. Le FP8 peut modifier les tokens générés. Les grandes matrices de projection de l’attention sont quantifiées sur 8 bits, leurs petites projections et poids de normalisation sont en BF16. Les scores et le softmax sont calculés en FP32.

Le menu **Paramètres** regroupe les autres réglages.

- **Mode de cache**. Automatique respecte le budget GPU des experts. **GPU → RAM → disque → réseau** utilise les caches par couche puis le stockage du navigateur et la source réseau sélectionnée. **Tout sur le GPU** tente de charger les 9 216 experts Q4, soit 3,16 Gio en plus des poids fixes et des buffers de calcul. Le moteur repasse aux caches par niveaux si l’allocation échoue.
- **Experts**. Le profil Q4 publié s’utilise avec le modèle préchargé. Le profil mixte optionnel remonte quatre experts de la couche 0 en Q8. À leur première utilisation, le navigateur télécharge les quatre paquets nécessaires au fil de leur sélection depuis OVH. Chaque paquet occupe 626 688 octets et son empreinte SHA-256 est vérifiée. Ces paquets sont quantifiés par groupes de 64 et sont conservés sur l’appareil. Les nouveaux experts d’un profil personnalisé peuvent être quantifiés par le navigateur à partir des matrices BF16 originales de Hugging Face. [Profil livré](precision-profile.json)
- **Génération**. Le contexte maximal demandé est de 32 768 tokens, partagé entre instructions, messages et réponse. Le modèle écrit par défaut jusqu’au token de fin, au bouton Arrêter ou au remplissage du contexte. Les réglages permettent aussi de fixer un plafond de sortie et de régler le cache de préfixes de 0 à 4 Gio.

Le moteur réutilise le plus long préfixe de tokens disponible avec l’état d’attention et l’état récurrent Mamba correspondants. **Nouvelle conversation** efface l’historique visible et conserve les instantanés en mémoire pour l’onglet. Un rechargement ou un changement de précision libère ces instantanés. [Vérifications numériques et mesures du moteur](performance.json)

## Hébergement statique

Depuis ce dossier, construire le site avec Python 3 puis servir le résultat.

```sh
python3 build_site.py
python3 -m http.server 8080 --directory dist
```

Ouvrir `http://localhost:8080/`. Sur Linux, `python3 serve.py --port 8080` construit aussi le site et lance Chromium avec un profil persistant et les options X11/Vulkan testées sur cette machine. Le répertoire `dist/` contient les fichiers HTML, CSS, JavaScript, le profil Q8 et les licences. Les poids sont identifiés par leur révision Hugging Face. La SPA utilise des chemins relatifs et fonctionne sous `/<nom-du-dépôt>/`.

Pour publier aussi sur GitHub Pages sur demande, utiliser ce dossier comme racine du dépôt et sélectionner **Settings → Pages → Source → GitHub Actions**. Le workflow construit et publie `dist/` sur déclenchement manuel. [Workflow du projet](.github/workflows/pages.yml) · [Documentation GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)

## Distribution des poids sur OVHcloud S3

Le transfert des poids se fait depuis la machine de préparation. `python3 upload_s3.py --plan` vérifie le checkpoint Q4 et le tokenizer locaux et affiche les deux clés d’objets prévues. Le total est de 4,88 Go. Le chemin comprend la révision du modèle.

L’outil d’upload lit le fichier privé `../.env`. Y renseigner `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `S3_ENDPOINT_URL` et `S3_BUCKET`. `AWS_SESSION_TOKEN` est facultatif pour des identifiants temporaires. Une fois le bucket prêt, utiliser `python3 upload_s3.py --upload` avec boto3 installé dans l’environnement Python. Le drapeau `--public-read` ouvre ces objets vérifiés à la lecture anonyme. `--q8-only --upload --public-read` fait de même pour les quatre experts Q8 préquantifiés. La commande conserve les objets existants dont les métadonnées correspondent.

Le navigateur doit pouvoir lire les deux objets en HTTPS et obtenir une réponse HTTP 206 à une requête de plage depuis l’origine de la SPA. La configuration CORS du bucket peut exposer les en-têtes `Content-Range` et `Content-Length`. Une fois la lecture vérifiée, renseigner la racine publique du bucket ou du CDN dans `MODEL_STORAGE_BASE` de `model-origin.js`, puis reconstruire le site. Le .env privé est en dehors du site. L’identité du cache disque repose sur la révision et le fichier, ce qui permet de réutiliser les poids reçus auparavant de Hugging Face. Le banc d’essai récupère les projections et les données BF16 de référence auprès de Hugging Face. Le bucket contient les versions quantifiées utilisées par le chat.

Pour publier le site lui-même, construire `dist/` puis exécuter `python3 publish_site_s3.py --publish` avec le même environnement Python. La publication utilise les noms, types MIME et fichiers de licence de la liste du build, puis publie `index.html` en dernier. L’URL HTTPS explicite de cet objet permet d’ouvrir le chat dans un contexte sécurisé pour WebGPU.

## Vérification

```sh
node --test tests/*.test.*
node --test tests/hf-storage-browser.mjs tests/hf-opfs-browser.mjs
node tests/calibration-browser.mjs http://127.0.0.1:8793/ --vulkan
node tests/browser-smoke.mjs http://127.0.0.1:8793/ --hf-direct
node tests/browser-smoke.mjs http://127.0.0.1:8793/ --hf-pinned
```

Le test de calibration ouvre Chromium avec un profil temporaire. La variable `BROWSER` permet de choisir le binaire Brave. Sur ce portable Linux, `--vulkan` sélectionne le GPU Intel via X11. Le test vérifie l’application des budgets, leur conservation au rechargement et la récupération du dernier palier après l’arrêt forcé d’un onglet de test.

Le 20 novembre 2026, Brave et Chromium sur le GPU Intel du portable ont tous deux chargé les 36 banques Q4, alloué et vérifié les sept tampons KV FP32 à leur capacité de 32 768 tokens, puis traité un prompt de 48 tokens. Brave sur le Pixel 8 Pro a réussi le même essai en FP8 et relu les sept lignes KV à la position 32 767. Les trois moteurs ont produit les mêmes deux prédictions. Les poids du test provenaient d’une copie locale du checkpoint, servie sur USB pour le téléphone. [Relevés de calibration et essais du moteur](validation-memoire.json)

Les tests couvrent les plages HTTP 206, les paquets Q4/Q8, les tailles exactes, l’épinglage, la reprise, la suppression et le cache de préfixes. Certains tests numériques utilisent un checkpoint de référence local lorsqu’il est disponible. Lors d’un essai à froid en mode résident sur le GPU Intel, Chromium a reçu les banques directement du CDN et répondu « 4 » à « Combien font 2 + 2 ? » avec 32 768 tokens de contexte et environ 5 min 27 s de préparation. La durée dépend du réseau.

La commande `--hf-direct` teste la source de poids actuellement configurée. Le test `--hf-pinned` utilise un profil Chromium temporaire et nécessite environ 5 Go dans ce profil. Il passe par le bouton de préchargement puis bloque les requêtes de poids avant de rouvrir la page, de générer une réponse et d’effacer les poids de test.

Depuis l’URL publique OVH, Chromium a préchargé 4 880 110 775 octets puis, après rechargement et blocage des URL des poids, a répondu « 4 » au calcul 2 + 2. Le compteur réseau est resté à zéro. Après suppression, le volume stocké est revenu à zéro. Les quatre paquets Q8 ont également été relus dans IndexedDB après une première lecture sur OVH.

Le 20 novembre 2026, le même chat Q4 a été mesuré sur un Pixel 8 Pro dans Brave 1.99.57 avec IndexedDB puis avec un prototype OPFS. Pour « Bonjour » (40 tokens avec le gabarit), quatre tokens de sortie, un cache GPU de 64 Mio et un cache RAM de 128 Mio, le délai entre l’envoi et le premier token est passé de 293,3 à 75,8 s. Les deux essais ont produit les mêmes tokens et lu 17,42 Go logiques dans le cache local. Le débit de décodage est passé de 0,051 à 0,151 token/s sur les trois intervalles mesurés. La préparation unique de la copie OPFS a pris 60,7 s, mesurées séparément. [Résultats du benchmark](benchmark-opfs.json)

Le 20 novembre 2026, après échauffement, huit paires de lectures alternées de 360 Kio depuis cette machine ont donné une médiane de 297 ms sur le bucket OVH et 64 ms sur le CDN Hugging Face. La sonde contournait IndexedDB et aucun préchargement ne tournait en parallèle. Ces durées portent sur les petites lectures réseau.

Le banc d’essai MoE est accessible depuis le lien en haut du chat. Il compare un bloc d’experts au calcul CPU et peut mesurer l’erreur de quantification par rapport à la référence BF16. [Mesure de calibration](mesure-mlx-couche0-graine42.json) · [Checkpoint Q4](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-MLX/tree/9878ae6397873e31547cde7e6daef5e7e3eb381b/q4e8) · [Modèle BF16](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/tree/b40f8165ee2254c18601220e19842600c6d91794) · [Licence modèle](licenses/MODEL-LICENSE) · [Notice](licenses/MODEL-NOTICE)
