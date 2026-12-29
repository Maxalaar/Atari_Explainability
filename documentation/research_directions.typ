#set document(title: "Axes de recherche en explicabilité", date: none)
#set page(paper: "a4", margin: (x: 2.3cm, y: 2.2cm), numbering: "1 / 1")
#set text(font: "Liberation Sans", size: 10.5pt, lang: "fr")
#set par(leading: 0.68em, spacing: 1em)
#set list(spacing: 0.75em, indent: 0.3em)
#set table(stroke: 0.5pt + luma(190), inset: 7pt)
#show heading.where(level: 1): it => block(above: 1.7em, below: 0.8em, sticky: true, text(size: 14pt, fill: rgb("#1f4e79"), it))
#show heading.where(level: 2): it => block(above: 1.2em, below: 0.65em, sticky: true, text(size: 10.5pt, it))
#show table.cell.where(y: 0): strong

#text(size: 20pt, weight: "bold")[Axes de recherche en explicabilité]

#text(fill: luma(90))[Suite de la thèse sur les clusters de représentations d'agents (Clustering Agent Representation) · 29 décembre 2026]

Cinq axes à creuser. *Leur numéro n'est pas un ordre d'importance.* Pour chacun : la question, ce qu'on sait déjà, ce qu'il faut faire, et ce qui permettrait de conclure.

#table(
  columns: (auto, 1fr, 1.25fr),
  table.header[Axe][Question][État],
  [1. Émergence], [Les représentations apparaissent-elles pendant l'apprentissage ?], [Montré en partie, sur Mario Bros],
  [2. Description], [Un modèle de langage peut-il donner leur sens aux clusters ?], [À faire ; noms donnés à la main sur trois jeux],
  [3. Dynamique], [Les graphes entre clusters expliquent-ils le comportement de l'agent ?], [Premiers graphes sur trois jeux],
  [4. Alternatives], [Les résultats dépendent-ils de la distance et du clustering choisis ?], [À faire],
  [5. Stabilité], [Les clusters résistent-ils au bruit, et les couches suivantes les utilisent-elles ?], [Protocole écrit, à lancer],
)

*Vocabulaire.* Les _imitateurs_ (politiques de substitution) sont des réseaux entraînés à reproduire l'agent. L'_universalité_ (CU) mesure l'accord entre leurs clusters. L'_ACU_ est cette universalité, moins celle qu'expliquent déjà les observations, les actions ou un réseau non entraîné.

= 1. L'émergence des représentations pendant l'apprentissage

*Question.* Si les clusters existaient déjà avant l'apprentissage, ils ne refléteraient que la structure du réseau et des images. Il faut donc montrer qu'ils apparaissent en apprenant.

== Ce qu'on sait (Mario Bros, trois imitateurs)
- À l'initialisation, l'ACU est légèrement négative dans toutes les couches (−0,04 à −0,11). Elle monte surtout pendant les 10 premières époques.
- L'ACU des convolutions suit la qualité de l'imitation. Celle de la couche dense 256 monte encore quand l'imitation ne progresse presque plus.
- Les couches se rapprochent de leur état final de bas en haut : époque 40 pour la troisième convolution, 300 pour la dernière couche dense (similarité CKA supérieure à 0,99).

== À faire
- Écrire un protocole unique, puis l'appliquer aux six jeux, avec plus de trois imitateurs.
- Garder les points de sauvegarde dès l'initialisation, plus serrés au début, là où presque tout se joue.
- À chaque point, mesurer ensemble les métriques (CU, abstraction, ACU), la qualité de l'imitation, le temps d'entraînement et la proximité avec la représentation finale.
- Séparer l'effet du temps de celui de l'imitation, par exemple avec des imitateurs entraînés sur moins de données.
- Étudier aussi l'agent d'origine pendant son apprentissage par renforcement : jusqu'ici, seuls les imitateurs ont été suivis.

*Pour conclure :* la même montée, depuis une valeur proche de zéro, sur plusieurs jeux et plusieurs graines aléatoires.

= 2. La description automatique des clusters

*Question.* Peut-on remplacer les noms donnés à la main par des descriptions produites automatiquement, et vérifier qu'elles sont justes ?

== À faire
- *Décrire.* Montrer à un modèle de vision et de langage de courts extraits vidéo de passages dans un cluster, et lui demander ce qu'ils ont en commun. Lui montrer aussi des extraits d'autres clusters, pour qu'il décrive ce qui distingue celui-ci.
- *Vérifier par classification.* Donner au modèle une nouvelle image et toutes les descriptions, puis lui demander à quel cluster elle appartient. La vraie réponse est connue : on obtient un score objectif.

== Précautions
- Tester sur des épisodes qui n'ont pas servi à écrire les descriptions.
- Comparer au hasard et à des descriptions mélangées entre clusters.
- Regarder les confusions cluster par cluster. Une erreur entre deux positions voisines de la raquette n'a pas le même sens qu'une erreur entre deux phases du jeu.
- Tester aussi de courts extraits : une image seule ne montre pas le mouvement, alors que l'agent voit quatre images successives.

*Pour conclure :* une classification nettement meilleure que les témoins. Un échec peut venir de la description, du modèle ou d'un cluster sans signification simple : il faudra distinguer ces cas.

= 3. Les graphes d'interaction entre l'agent et l'environnement

*Question.* En représentant une partie comme un trajet entre clusters, comprend-on mieux la dynamique, vue par l'agent ?

== Ce qu'on sait
- Les graphes de trois jeux montrent des structures différentes : positions de la raquette pour Breakout, phases d'une vague pour Space Invaders, surtout des positions de Mario pour Mario Bros.
- Connaître les deux derniers clusters plutôt qu'un seul améliore la prédiction du suivant de 6 à 17 points. Une bonne part vient sans doute d'allers-retours aux frontières.

== À faire
- Construire les graphes avec les descriptions de l'axe 2 plutôt qu'avec des noms donnés à la main.
- Refaire la prédiction sans les visites d'un seul pas, pour écarter les allers-retours.
- Chercher ce que le graphe apprend de nouveau : chemins qui mènent à un échec, boucles, stratégies distinctes, différences entre deux agents.

*Pour conclure :* le graphe doit permettre de prédire ou d'expliquer un comportement qu'on ne voyait pas sans lui, par exemple annoncer une fin de partie.

= 4. D'autres distances, d'autres clusters, d'autres hypothèses

*Question.* Les résultats actuels reposent sur les k-moyennes et la distance euclidienne. Que deviennent-ils avec d'autres choix ?

#table(
  columns: (1fr, 1.9fr),
  table.header[Piste][Ce qu'elle apporterait],
  [Clustering hiérarchique], [Voir si les clusters fins s'emboîtent dans les grossiers, sans fixer leur nombre à l'avance],
  [Clustering par densité], [Accepter des formes quelconques et des points sans cluster ; vérifier s'il existe de vrais groupes séparés],
  [Transport optimal], [Comparer des clusters comme des nuages de points, et des espaces de dimensions différentes],
  [Trustworthiness], [Ce n'est pas un clustering : elle mesure si les voisins sont conservés d'un espace à l'autre, par exemple entre deux couches],
  [Superposition], [Hypothèse concurrente : les concepts seraient des directions qui se combinent, et non des groupes],
)

== À faire
- Comparer les méthodes sur les mêmes représentations, avec les mêmes métriques et les mêmes témoins.
- Pour la superposition, extraire des directions (par exemple avec des autoencodeurs parcimonieux). Comparer ensuite clusters et directions : lesquels se retrouvent le mieux d'un imitateur à l'autre et prédisent le mieux les actions ?

*Pour conclure :* des clusters retrouvés par plusieurs méthodes sont plus crédibles. S'ils changent avec chaque méthode, ils décrivent surtout l'outil. Clusters et directions peuvent aussi être complémentaires.

= 5. La stabilité des représentations et les bases théoriques

*Question.* Une représentation robuste au bruit a-t-elle une structure en clusters ? Les clusters regroupent-ils ce que la suite du réseau n'a pas besoin de distinguer ?

== À faire, dans cet ordre
+ *Liens entre couches voisines.* Croiser les clusters de la couche N et de la couche N+1 pour les mêmes observations : sont-ils conservés, fusionnés, découpés ou redistribués ? Comparer à un réseau non entraîné.
+ *Bruit gaussien.* Ajouter un bruit croissant à la couche N et mesurer quand les clusters de la couche N+1 changent, près et loin des frontières.
+ *Échanges partiels.* Déplacer une représentation vers celle d'une autre observation, du même cluster ou d'un autre, à distance égale.

== Précautions
- Un échange _complet_ n'est pas une perturbation : la suite du réseau calcule simplement ce qu'elle calcule déjà pour l'autre observation. L'étape 1 donne donc la même information.
- La stabilité au fil de l'entraînement (axe 1) et la résistance au bruit sont deux propriétés différentes. Leur lien reste à démontrer.

*Pour conclure :* à distance égale, rester dans un cluster doit perturber la suite nettement moins qu'en sortir, et cet écart doit être absent ou plus faible sur un réseau non entraîné.

= Comment les axes s'articulent

- *L'axe 2 alimente l'axe 3 :* des graphes lisibles demandent des clusters bien décrits.
- *Les axes 4 et 5 consolident les autres :* si les clusters dépendent de la méthode ou ne jouent aucun rôle dans le réseau, les descriptions et les graphes perdent de leur portée.
- *L'axe 1 demande le plus de calcul :* ses points de sauvegarde peuvent servir aux axes 4 et 5, d'où l'intérêt de bien fixer le protocole avant de lancer les entraînements.

*Proposition de départ :* commencer par l'étape 1 de l'axe 5, qui ne demande aucun entraînement. En parallèle, préparer le protocole de l'axe 1 et un premier essai de l'axe 2 sur Space Invaders, dont les clusters se lisent bien.
