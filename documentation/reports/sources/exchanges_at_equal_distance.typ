#set document(title: "À distance égale, les clusters comptent-ils ?", date: none)
#set page(paper: "a4", margin: (x: 2.1cm, y: 1.7cm), numbering: "1 / 1")
#set text(font: "Liberation Sans", size: 10pt, lang: "fr")
#set par(leading: 0.68em, spacing: 1em)
#set list(spacing: 0.75em, indent: 0.3em)
#set table(stroke: 0.5pt + luma(190), inset: 6.5pt)
#show heading.where(level: 1): it => block(above: 1.6em, below: 0.8em, sticky: true, text(size: 14pt, fill: rgb("#1f4e79"), it))
#show table.cell.where(y: 0): strong
#show figure.caption: set text(size: 9.5pt, fill: luma(70))

#text(size: 16pt, weight: "bold")[À distance égale, les clusters comptent-ils ?]

#text(fill: luma(90))[Test principal de la procédure du 27 décembre · Space Invaders, Breakout, Mario Bros · 30 décembre 2026]

*En bref.* On échange la représentation d'une observation avec celle d'une autre, du même cluster ou d'un autre cluster, *à la même distance*. Si les clusters regroupent ce que la suite du réseau traite comme équivalent, l'échange dans le même cluster doit moins la perturber.

- *Le cluster suivant change bien moins souvent,* mais cet écart est aussi grand, ou plus grand, dans presque toutes les couches des réseaux non entraînés. Il ne vient donc pas de l'apprentissage.
- *Le reste ne montre presque aucun écart :* la représentation suivante bouge autant, et l'action la plus probable change aussi souvent.
- *L'hypothèse n'est donc pas soutenue,* dans aucun des trois jeux, avec les k-moyennes et la distance euclidienne.

= Ce qui a été mesuré

2 000 observations par jeu, tirées de parties nouvelles, que ni les imitateurs ni les k-moyennes n'ont vues. Chacune est comparée à 20 000 autres, prises dans d'autres épisodes et rangées par distance. On compare « même cluster » et « autre cluster » entre partenaires de même rang : leurs distances moyennes sont égales à 1 % près. Trois imitateurs et trois réseaux non entraînés, K de 2 à 20.

*La réduction* dit de combien l'échange dans le même cluster perturbe moins. *0 %* : le cluster n'apprend rien de plus que la distance. *100 %* : il ne perturbe plus rien.

*Un témoin ajouté : le découpage au hasard.* L'espace est découpé autour de K observations tirées au sort, pour savoir ce que donne n'importe quelle frontière.

= 1. Le cluster suivant change moins, mais aussi sans apprentissage

#figure(image("/figures/three_games/exchanges_at_equal_distance/exchange_distances.png", width: 92%), caption: [Mesure principale (M1), pour la couche étudiée dans chaque jeu. Bandes : intervalles à 95 %.])

Dans ces trois couches, l'écart est net à toutes les distances, et bien plus grand qu'avec un découpage au hasard. Mais il existe aussi dans les réseaux non entraînés. Il suffit en effet qu'une couche conserve à peu près les mêmes régions que la précédente pour qu'il apparaisse. La procédure prévoyait ce cas : « l'effet vient de l'architecture, pas de l'apprentissage ».

= 2. Au-delà des clusters, presque aucun écart

#figure(image("/figures/three_games/exchanges_at_equal_distance/exchange_reductions.png", width: 84%), caption: [Réduction dans chaque couche, pour les trois mesures : M1, M2 et M3.])

- *Distance dans la couche suivante (M2) :* la réduction va de −5 à 4 % dans les imitateurs. Le cluster n'ajoute presque rien à la distance.
- *Actions (M3) :* la divergence est souvent plus grande dans le même cluster, jusqu'à 60 % de plus. Il ne faut pas y lire un effet des clusters. Quand on regarde simplement si l'action la plus probable change, l'écart disparaît (de −2 à 1 %). La divergence est probablement dominée par quelques cas où le réseau est très sûr de lui, ce qui reste à vérifier.
- *Seule exception :* dans la dernière couche de Space Invaders, l'action la plus probable change 6 % moins souvent dans le même cluster.

= Ce qu'on peut en conclure, et ce qu'on ne peut pas

*Ces clusters sont surtout des régions proches.* À distance égale, y rester ou en sortir change à peu près autant la suite du réseau. Ils ne donnent donc pas, à eux seuls, la base empirique cherchée pour l'hypothèse « une représentation robuste au bruit a une structure en clusters ».

*Cela n'enlève rien à deux autres résultats :* les imitateurs retrouvent les mêmes clusters, et ces clusters décrivent bien des situations de jeu.

*Limites :*
- seuls les k-moyennes et la distance euclidienne sont testés ; elles donnent le même poids à toutes les directions, alors que le réseau en utilise sans doute certaines plus que d'autres ;
- les échanges sont complets ; les échanges partiels (α = 0,25 et 0,5) et le bruit près des frontières restent à faire ;
- trois réseaux de chaque sorte, dont les différences ne sont pas comptées dans les intervalles.

= Suite proposée

Refaire ce test avec une distance qui tient compte de ce que le réseau utilise, en pesant chaque direction par son effet sur la sortie. Si des clusters formés ainsi passent le test, la théorie tient, mais pas avec la distance euclidienne. Sinon, il faudra plutôt chercher des directions que des groupes (la superposition, axe 4).
