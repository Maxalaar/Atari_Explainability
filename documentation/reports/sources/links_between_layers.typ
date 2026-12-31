#set document(title: "Une perturbation se répand-elle d'une couche à l'autre ?", date: none)
#set page(paper: "a4", margin: (x: 2.1cm, y: 1.7cm), numbering: "1 / 1")
#set text(font: "Liberation Sans", size: 10pt, lang: "fr")
#set par(leading: 0.68em, spacing: 1em)
#set list(spacing: 0.75em, indent: 0.3em)
#set table(stroke: 0.5pt + luma(190), inset: 6.5pt)
#show heading.where(level: 1): it => block(above: 1.6em, below: 0.8em, sticky: true, text(size: 14pt, fill: rgb("#1f4e79"), it))
#show table.cell.where(y: 0): strong
#show figure.caption: set text(size: 9.5pt, fill: luma(70))

#text(size: 16pt, weight: "bold")[Une perturbation se répand-elle d'une couche à l'autre ?]

#text(fill: luma(90))[Premiers résultats autour de la procédure de test du 27 décembre · Space Invaders, Breakout, Mario Bros · 29 décembre 2026]

*En bref.* On perturbe la représentation d'une observation dans une couche et on regarde si elle change de cluster dans les couches suivantes.

- *Le réseau n'éteint pas les perturbations :* leur effet sur les clusters grandit avec la profondeur, dans les trois jeux.
- *L'apprentissage accentue souvent cet effet :* un petit échange dans la première couche change plus les clusters de la dernière dans les imitateurs que dans des réseaux non entraînés.
- *Le test principal de la procédure n'est pas encore fait :* comparer « même cluster » et « autre cluster » à distance égale. Ces résultats ne permettent donc pas de conclure sur l'hypothèse des clusters.

= Ce qui a été mesuré

Trois imitateurs (« réseau entraîné » dans les figures) et trois réseaux non entraînés par jeu, sept couches, 20 000 observations regroupées par k-moyennes. Tous les résultats sont des moyennes sur K de 2 à 20, avec le même K dans toutes les couches. Les centres des clusters restent fixes. Deux perturbations, chacune testée dans chaque couche sur 4 000 observations :

- *L'échange complet* (α = 1) avec le plus proche voisin dans la couche, pris dans un autre épisode ; et, pour comparer, avec une observation du même cluster.
- *Le bruit gaussien,* d'amplitude 0,1 à 2. À 1, le bruit est aussi grand que la dispersion de la couche.

*Le score.* C'est la mesure M1 (l'observation a-t-elle changé de cluster ?), rapportée au hasard. *0* : aucune observation ne change de cluster. *100* : autant de changements qu'en l'échangeant avec une observation tirée au sort. Un bruit très fort peut dépasser 100, car il pousse le réseau hors de ses états habituels.

= 1. Les clusters de deux couches voisines se correspondent en partie

#figure(image("/figures/three_games/links_between_layers/links_between_layers.png"), caption: [Part de l'information sur le cluster de la couche suivante donnée par le cluster de la couche actuelle, sans perturbation.])

Dans les réseaux non entraînés, les clusters passent assez bien d'une couche à l'autre. Dans les imitateurs, ils sont davantage réorganisés, surtout dans les dernières couches ; dans Breakout, aussi dès conv 2. Ce n'est pas un effet du tirage des k-moyennes : relancées avec une autre graine sur la même couche, elles conservent environ 90 % de l'information dans les imitateurs.

= 2. Un voisin perturbe peu la couche suivante

#figure(image("/figures/three_games/links_between_layers/exchange_next_layer.png"), caption: [Score dans la couche suivante, après un échange complet.])

Échanger avec le plus proche voisin change deux à treize fois moins le cluster suivant qu'échanger avec une observation quelconque du même cluster. Mais ce voisin est aussi *bien plus proche* : la distance peut suffire à l'expliquer. C'est exactement ce que le contrôle à distance égale doit démêler.

= 3. L'effet s'accumule avec la profondeur

#figure(image("/figures/three_games/links_between_layers/exchange_spread.png", width: 92%), caption: [Échange avec le plus proche voisin. Chaque ligne suit une perturbation, de la couche où elle est faite jusqu'à la dernière.])

Après un échange dans conv 1, voici le score dans la dernière couche (dense 128) :

#table(
  columns: (1fr, 1fr, 1fr),
  table.header[Jeu][Imitateurs][Réseaux non entraînés],
  [Space Invaders], [57], [13],
  [Breakout], [80], [38],
  [Mario Bros], [48], [34],
)

Les trois imitateurs d'un même jeu donnent presque la même valeur (4 points d'écart au plus). L'écart avec les réseaux non entraînés se réduit quand on perturbe plus tard ; à partir de dense 256, il n'est plus net que dans Space Invaders.

= 4. Le bruit gaussien va dans le même sens

#figure(image("/figures/three_games/links_between_layers/noise_amplitudes.png"), caption: [Score dans la dernière couche, selon l'amplitude du bruit et la couche où il est ajouté (imitateurs).])

L'effet augmente régulièrement avec l'amplitude, sans seuil net. À 0,1, il reste faible (12 au plus). Conv 1 n'est particulièrement sensible que dans Breakout.

#figure(image("/figures/three_games/links_between_layers/noise_size.png"), caption: [Taille du bruit ajouté dans conv 1 (amplitude 1), relative à la dispersion de chaque couche.])

*La taille du bruit et son effet sur les clusters sont deux choses différentes.* Dans Space Invaders et Mario Bros, le bruit rétrécit en traversant le réseau, et pourtant les observations changent de plus en plus de cluster. Dans Breakout, il grandit, mais de façon variable d'un imitateur à l'autre.

= Ce qu'on peut en conclure, et ce qu'on ne peut pas

L'idée simple « le réseau absorbe le bruit couche après couche » n'est pas confirmée. Ce n'est pas forcément un défaut : pour bien jouer, un réseau doit réagir à de petits détails, comme la position de la balle. Il pourrait effacer l'inutile et amplifier l'utile, mais ces tests ne le montrent pas.

Par rapport à la procédure du 27 décembre, il manque :

- *la comparaison intra / inter à distance égale,* le contrôle qui « décide de tout » ;
- les échanges partiels (α = 0,25 et 0,5) ;
- la séparation entre observations proches et éloignées d'une frontière, pour le bruit ;
- des observations jamais vues : celles utilisées ici ont servi à ajuster les k-moyennes et viennent du jeu de données des imitateurs ;
- les intervalles de confiance par bootstrap.

*Autre limite :* dans la dernière couche des réseaux non entraînés de Mario Bros, les clusters sont instables d'une graine à l'autre. La comparaison y est donc moins sûre.

= Suite proposée

Faire la comparaison intra / inter à distance égale, sur les trois jeux et toutes les couches, avec les réseaux non entraînés comme référence. C'est elle qui dira si les clusters regroupent vraiment ce que la suite du réseau traite comme équivalent, ou s'ils ne sont que des régions proches.
