#set document(title: "Bruit dans les représentations : que doit-on à l'apprentissage ?", date: none)
#set page(paper: "a4", margin: (x: 2.1cm, y: 1.7cm), numbering: "1 / 1")
#set text(font: "Liberation Sans", size: 10pt, lang: "fr")
#set par(leading: 0.68em, spacing: 1em)
#set list(spacing: 0.75em, indent: 0.3em)
#set table(stroke: 0.5pt + luma(190), inset: 6.5pt)
#show heading.where(level: 1): it => block(above: 1.6em, below: 0.8em, sticky: true, text(size: 14pt, fill: rgb("#1f4e79"), it))
#show table.cell.where(y: 0): strong
#show figure.caption: set text(size: 9.5pt, fill: luma(70))

#text(size: 16pt, weight: "bold")[Bruit dans les représentations : que doit-on à l'apprentissage ?]

#text(fill: luma(90))[Réseaux entraînés et non entraînés · Space Invaders, Breakout, Mario Bros · 31 décembre 2026]

*En bref.* On ajoute un petit bruit gaussien dans une couche et on suit son effet dans les couches suivantes, sur les clusters et sur l'action. Chaque mesure est refaite dans des réseaux non entraînés de même architecture : ce qui s'y retrouve ne vient pas de l'apprentissage.

- *Un réseau non entraîné transmet presque tous les bruits de la même façon.* Un réseau entraîné fait le tri : dans les convolutions, il est bien plus sensible aux variations qui suivent la dispersion des observations qu'aux autres.
- *Il n'est pas pour autant insensible aux autres variations.* Elles traversent le réseau et changent parfois l'action.
- *Deux effets observés ne viennent pas de l'apprentissage :* la croissance de l'effet du bruit blanc sur les clusters avec la profondeur, et le fait que les clusters de la dernière couche ne voient pas certains bruits.

= Ce qui a été mesuré

Trois imitateurs (« réseau entraîné ») et trois réseaux non entraînés par jeu, sept couches, des k-moyennes avec K de 2 à 20. Les observations d'une couche y forment un nuage de points ; sa *dispersion* est l'écart typique des points à leur centre. Sauf mention contraire, le bruit a une taille de *10 % de la dispersion* de la couche où il est ajouté, ce qui rend les couches comparables. Trois bruits de même taille :

#table(columns: (auto, 1fr),
  [Bruit], [Directions touchées],
  [De la forme du nuage], [Celles où les observations varient, en proportion de leur variation],
  [Blanc], [Toutes, également],
  [Hors du nuage], [Seulement celles où les observations ne varient presque pas (hors des directions qui portent 99 % de la variance)],
)

La différence compte : conv 1 a 15 376 dimensions, mais les observations n'en occupent vraiment que 10 à 28. Un bruit blanc y tombe donc presque entièrement à côté du nuage.

= Bilan : apprentissage, architecture ou méthode ?

#table(columns: (2.3fr, 0.9fr, 0.9fr, 1.6fr),
  [Observation], [Entraîné], [Non entraîné], [Origine],
  [Le bruit de la forme du nuage est amplifié (conv 1 à dense 128)], [119 à 321], [107 à 109], [Apprentissage ; faible dans Mario Bros],
  [Le bruit blanc est absorbé (conv 2 à dense 128)], [59 à 82], [89 à 91], [Surtout l'apprentissage],
  [L'effet du bruit blanc sur les clusters grandit avec la profondeur], [Oui], [Oui], [Surtout l'architecture],
  [La sortie est plus sensible aux directions du nuage (conv 2 et 3)], [1,7 à 2,7 fois], [1,0 à 1,3 fois], [Surtout l'apprentissage],
  [Les clusters de dense 128 ignorent le bruit hors du nuage], [Oui], [Oui], [Méthode (k‑moyennes)],
)

= 1. La taille du bruit : le réseau entraîné fait le tri

#figure(image("/figures/three_games/noise_in_the_representations/noise_transmission_shaped.png", width: 100%), caption: [Bruit de la forme du nuage. Entraîné en haut, non entraîné en bas.])

#figure(image("/figures/three_games/noise_in_the_representations/noise_transmission_white.png", width: 100%), caption: [Bruit blanc. Entraîné en haut, non entraîné en bas.])

- *Non entraîné :* les deux bruits passent presque inchangés (84 à 110), quelle que soit la couche.
- *Entraîné, forme du nuage :* le bruit est amplifié. De conv 1 à dense 128, il atteint 321 dans Space Invaders, 181 dans Breakout et 119 dans Mario Bros, contre 107 à 109 sans apprentissage.
- *Entraîné, bruit blanc :* ajouté dans conv 2, il est réduit à 82, 59 et 60, contre 89 à 91 sans apprentissage.
- *Exception :* dans conv 1 de Breakout, le bruit blanc est amplifié lui aussi (164), avec de grands écarts entre les trois imitateurs. Ce n'est pas expliqué.

= 2. Les clusters : une partie de l'effet vient de l'architecture

Ici, 100 correspond au nombre de changements de cluster que cause un bruit de la forme du nuage ajouté directement dans la couche observée.

#figure(image("/figures/three_games/noise_in_the_representations/noise_clusters_shaped.png", width: 100%), caption: [Changements de cluster, bruit de la forme du nuage.])

#figure(image("/figures/three_games/noise_in_the_representations/noise_clusters_white.png", width: 100%), caption: [Changements de cluster, bruit blanc. Bleu : moins de changements que la référence, et non « atténué en chemin » ; l'évolution se lit de gauche à droite.])

- *Forme du nuage : l'effet est appris, mais inégal.* Sans apprentissage, rien ne change en route (92 à 108). Avec, de conv 1 à dense 128, on atteint 280 dans Space Invaders, 130 dans Breakout et 120 dans Mario Bros. Dans Breakout, cette hausse n'apparaît que pour un bruit ajouté dans conv 1.
- *Bruit blanc : la croissance avec la profondeur vient surtout de l'architecture.* Le bruit blanc change presque partout moins de clusters que la référence, avec ou sans apprentissage : d'où le bleu. Mais le long d'une ligne, son effet augmente, dans les réseaux non entraînés aussi (de 1–3 dans conv 1 à 43–70 dans dense 128). Cela corrige la note du 29 décembre, qui n'utilisait que ce bruit.
- *Ces cartes ne montrent pas que l'apprentissage protège les clusters du bruit blanc.* De conv 1 à dense 128, l'entraîné donne 95 contre 48 dans Space Invaders, 116 contre 43 dans Breakout, et 48 contre 70 dans Mario Bros, seul jeu où il est moins touché. La sélectivité apprise se voit sur la taille du bruit (partie 1) et sur l'action (partie 3).

#block(sticky: true)[Part des observations qui changent de cluster dans dense 128, pour un bruit ajouté dans conv 1 (moyenne sur K) :]

#table(columns: (1fr, auto, auto, auto, auto), align: (left, center, center, center, center),
  [Jeu], [Forme : entraîné], [non entraîné], [Blanc : entraîné], [non entraîné],
  [Space Invaders], [15,3 %], [2,5 %], [5,1 %], [1,2 %],
  [Breakout], [9,0 %], [6,1 %], [8,1 %], [2,6 %],
  [Mario Bros], [6,3 %], [4,7 %], [2,5 %], [3,1 %],
)

*Bruits plus petits et nombre de clusters.* De 1 à 10 % de la dispersion, les changements restent à peu près proportionnels au bruit : il n'y a pas de seuil sous lequel les clusters résisteraient. Avec un bruit de la forme du nuage, les réseaux entraînés changent plus que les non entraînés pour tous les K de 2 à 20. À 1 %, l'écart devient toutefois négligeable dans Mario Bros (0,54 contre 0,49 %).

= 3. L'action : la sélectivité des convolutions est surtout apprise

Ce test porte sur 20 000 observations de parties jamais vues. L'action la plus probable d'un réseau non entraîné ne change jamais, car sa sortie dépend à peine de l'observation. On mesure donc de combien les probabilités des actions bougent, en pourcentage de ce que donne l'échange avec une autre observation.

#figure(image("/figures/three_games/noise_in_the_representations/noise_outputs.png", width: 100%), caption: [Changement de la sortie selon la couche où le bruit est ajouté. Bandes : écart entre les trois réseaux.])

#block(sticky: true)[Le tableau donne la *sélectivité* : combien de fois le bruit de la forme du nuage change plus la sortie que le bruit hors du nuage. À 1, le réseau ne fait pas de différence.]

#set block(breakable: false)
#table(columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), align: (left, center, center, center, center, center, center),
  table.header([Bruit ajouté dans], [Space Inv. entraîné], [non entraîné], [Breakout entraîné], [non entraîné], [Mario Bros entraîné], [non entraîné]),
  [conv 1], [*3,45*], [1,40], [*1,22*], [1,15], [*2,46*], [1,28],
  [conv 2], [*2,69*], [1,27], [*2,35*], [1,11], [*1,98*], [1,18],
  [conv 3], [*1,99*], [1,14], [*1,96*], [1,04], [*1,70*], [1,06],
  [conv 4], [*1,44*], [1,03], [*1,31*], [0,95], [*1,19*], [1,02],
  [dense 512], [*0,95*], [1,04], [*0,82*], [0,98], [*0,82*], [1,03],
  [dense 256], [*0,68*], [1,02], [*0,72*], [1,00], [*0,97*], [1,02],
  [dense 128], [*2,97*], [0,99], [*4,30*], [0,95], [*2,21*], [1,01],
)

- *Convolutions 1 à 3 :* le réseau entraîné est nettement plus sélectif, sauf dans conv 1 de Breakout. L'architecture donne une petite part de l'effet, surtout dans conv 1.
- *Dense 512 et 256 :* la sélectivité disparaît ou s'inverse légèrement. Cela semble appris, mais l'écart est faible et certains réseaux des deux sortes se recouvrent.
- *Dense 128 :* le réseau entraîné redevient sélectif, le non entraîné ne l'est pas.

*Moins sensible ne veut pas dire insensible.* Dans les réseaux entraînés, le bruit hors du nuage ajouté dans conv 2 change encore l'action la plus probable dans 5,1 % des cas (Space Invaders), 3,2 % (Breakout) et 6,8 % (Mario Bros), contre 13,2, 7,4 et 13,0 % pour celui de la forme du nuage.

= 4. Ce que les clusters ne voient pas

Dans dense 128, le bruit hors du nuage ne change presque aucun cluster (0,05 % au plus), alors qu'il change l'action la plus probable dans 4,7 à 18,9 % des cas dans les réseaux entraînés.

*Ce n'est pas une propriété apprise.* Dans les réseaux non entraînés, ce bruit ne change presque aucun cluster non plus (0,06 % au plus), et il déplace la sortie autant que l'autre bruit. La cause est la méthode : les k-moyennes suivent les directions de grande variance. L'apprentissage réduit même le problème, puisque la sortie y dépend davantage des directions du nuage.

= Conclusion

L'apprentissage rend les convolutions plus sensibles aux variations qui suivent la dispersion des observations qu'aux autres. Dire que le réseau est « robuste » ou « insensible » au reste serait faux.

*Limites :*
- trois réseaux de chaque sorte et trois jeux ; les petits écarts ne sont pas sûrs ;
- la sortie des réseaux non entraînés bouge extrêmement peu : seules les comparaisons relatives ont un sens ;
- à taille égale, le bruit hors du nuage est fort pour ses directions, ce qui peut expliquer une partie de l'inversion dans les couches denses ;
- les parties 1 et 2 portent sur les observations qui ont servi à former les clusters ; les tailles ont été confirmées sur des parties jamais vues ;
- on mesure l'action, pas le score au jeu.

= Suite proposée

Former des clusters avec une distance qui pèse chaque direction par son effet sur l'action, puis refaire ces tests, toujours avec les réseaux non entraînés comme référence.
