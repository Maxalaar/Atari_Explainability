from atari_protocol import atari_configuration

mario_bros = atari_configuration('mario_bros')

# Cluster transitions: dense 256 (representation 6), the best single layer (the deep latent space's mean ACU is higher,
# but it is not one layer; the user's choice, 2026-12-27); K by the protocol's rule (highest ACU from 4 on).
mario_bros.cluster_transitions_configuration.representation = 6
# 12 clusters (ACU 0.27, K = 4 within 0.01). Names given on 2026-12-27 from each cluster's images and from measures on
# the renderings dataset (6 390 steps, its colours): Mario's floor (counted from the top: the top floor, the second,
# the third, the ground) and column, whether the POW block is intact, the enemies' pixels; with each cluster's reward
# per step and actions (summary.md). Provisional: the clusters of dense 256 are weakly universal (ACU 0.27).
mario_bros.cluster_transitions_configuration.cluster_names = {
    0: 'Top floors, right of centre',
    1: 'No enemy on screen',
    2: 'Second floor, left',
    3: 'Ground, under the POW block',
    4: 'Top floor, left, going right',
    5: 'Second floor, centre',
    6: 'Ground, POW block intact',
    7: 'Top floor, left, scoring',
    8: 'Top floor, right, scoring',
    9: 'Many enemies, late in the game',
    10: 'Second floor, right',
    11: 'Top floors, going left',
}
# From the ground up, then the two clusters that are not a place.
mario_bros.cluster_transitions_configuration.cluster_order = [6, 3, 2, 5, 10, 11, 4, 7, 0, 8, 1, 9]
