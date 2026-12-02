# STARS person to SCAND track matching

15,231 released person targets in 3,052 episodes. Thresholds were frozen on SocialNav-SUB (`validate_sns`); no STARS label was used.

## Status by split

| split   |   ambiguous |   episode_ambiguous |   lidar_candidate |   probable |   verified |
|:--------|------------:|--------------------:|------------------:|-----------:|-----------:|
| train   |        2897 |                  74 |              4666 |       1172 |       2376 |
| val     |        1185 |                  12 |              1547 |        437 |        865 |

## Status by released class (all splits)

| status            |   avoid |   follow |   overtake |   yield |   not_consider |
|:------------------|--------:|---------:|-----------:|--------:|---------------:|
| ambiguous         |     430 |      259 |         19 |       8 |           3366 |
| episode_ambiguous |       3 |        3 |          0 |       0 |             80 |
| lidar_candidate   |     508 |      279 |         27 |       6 |           5393 |
| probable          |     192 |      222 |          3 |       5 |           1187 |
| verified          |     287 |      351 |          2 |       5 |           2596 |

## Class support kept as verified

| label        |   ambiguous |   episode_ambiguous |   lidar_candidate |   probable |   verified |   share_verified |
|:-------------|------------:|--------------------:|------------------:|-----------:|-----------:|-----------------:|
| avoid        |         430 |                   3 |               508 |        192 |        287 |            0.202 |
| follow       |         259 |                   3 |               279 |        222 |        351 |            0.315 |
| overtake     |          19 |                   0 |                27 |          3 |          2 |            0.039 |
| yield        |           8 |                   0 |                 6 |          5 |          5 |            0.208 |
| not_consider |        3366 |                  80 |              5393 |       1187 |       2596 |            0.206 |

## Strong flag

2,307 verified people are also chosen independently by the image-space rule (SNS: 100% precise on 49 people).

## Cue coverage on verified rows

64,820 person-rows (20 per person). Camera track present in 76.3%; of present rows: pose 78.4%, head with face 38.4%, body yaw 78.2%.

## Episodes

| status    |   count |
|:----------|--------:|
| unique    |    3027 |
| ambiguous |      25 |
