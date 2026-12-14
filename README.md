# Player personalization with cosine similarity

**Decision:** suggest one-time fictional game events based on a player's earlier event participation. Compare item-based cosine recommendations with a popularity baseline; offline relevance alone does not establish increased engagement or revenue. The catalog choice is a concrete demonstration, not a statement about any game's actual content.

## Synthetic experiment

500 simulated players, 60 fictional events with four latent topics; each player has six earlier and three later distinct interactions. Ten histories are removed to test the cold-start fallback. Similarity, popularity and filtering use only the earlier matrix; later interactions are used only for evaluation. All items are assumed available throughout. This is a simulated ordering, not real timestamped telemetry or an exposure-aware causal evaluation.

| Model | Precision@5 | Recall@5 | Catalog coverage | Mean topic count |
|---|---:|---:|---:|---:|
| Popularity | 0.088 | 0.147 | 15% | 2.79 |
| Item cosine | 0.154 | 0.257 | 90% | 1.78 |

The synthetic cosine model retrieves more later interactions and reaches more items, while showing fewer topics in each five-item list. The simulator embeds topic preferences, making this favorable to similarity methods; results cannot be extrapolated to real players. Catalog coverage is the fraction of items recommended to at least one player. Distinct topics is a simple list-diversity measure, not a fairness metric.

## Approach

Each item vector contains earlier player participation. Pairwise item cosine similarity is computed using training interactions only; each seed item keeps its 15 most similar neighbors and a player's scores sum similarities of earlier items. Already consumed events are filtered. Zero item vectors are safe; a player with no history or no similarity signal gets training-popularity fallback. Ties use stable item order. Cold new items have no interactions and receive zero cosine score; popularity fallback does not solve cold-item exposure. Content metadata, exploration and item availability would require further design.

The same set of unique items is eligible in the later period. No experiment or uplift is simulated. For real data, reconstruct features and item availability as of scoring, separate train/validation/test chronologically, consider unseen/unexposed items and repeatability rules, and test robustness against popularity bias and sparse users. User IDs and generated interactions are synthetic.

## Run

Python 3.11+: `pip install -r requirements.txt`, then `python recommender.py` and `python -m unittest discover -s tests -v`. Seed is fixed and can be overridden. Results are generated in `results/metrics.json`. This is a research prototype, not a serving system; production requires privacy, eligibility, monitoring, scalability and online validation. A future A/B test should define a randomization unit, exposure, primary engagement metric, novelty and player-experience guardrails, and analyze assigned users.
