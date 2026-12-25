# Can a model recognise fake news from outlets it has never seen?

**Question.** A model learns from some Albanian news outlets. Can it then recognise unreliable news from other outlets?

**Data.** 11,961 articles in Albanian from 31 outlets in Albania and Kosovo: 18 outlets labelled reliable ("real") and 13 labelled unreliable ("fake").

**Answer.** Not reliably. On the one split of my graduation project, two classical models look good. On average over 50 splits they are only a little better than guessing, and a large language model is not better than guessing.

| Model | AUC, mean of 50 splits (SD) | Splits below 0.5 | AUC on the thesis split |
|---|---|---|---|
| LightGBM | 0.555 (0.141) | 19 of 50 | 0.783 |
| Random Forest | 0.585 (0.141) | 15 of 50 | 0.754 |
| Transformer (XLM-RoBERTa-large) | 0.468 (0.069) | 34 of 50 | 0.403 |

<sub>AUC is the chance that a random "fake" article gets a higher score than a random "real" one: 0.5 is guessing, 1.0 is perfect. SD: standard deviation over the splits. No outlet is in both training and test. The thesis split is one of the 50.</sub>

**The main lesson.** With a random split of the articles, the same transformer design reaches an AUC of 0.834. But then every outlet is in training and in test, and the model can recognise the outlet instead of the fake news. When the test outlets are new, the score falls to guessing.

<img src="results/figures/models_50_splits.png" width="760" alt="Test AUC on 50 splits for three transformer tests and two classical models. The dots are spread widely around 0.5, and the thesis split is among the best for the classical models.">

*Each dot is one split. The diamond is the split of the thesis. For the classical models it was a lucky one.*

## What I corrected

My graduation project first reported an AUC of **0.826** for the transformer and called it the best model. **That was wrong.** The number came from a random split of the articles, with all outlets in both parts. It could not be compared with the classical models, which were tested on new outlets.

I then tried to improve the transformer in a fair way: 38 candidates with four language models, chosen in every split on validation outlets only. The result was 0.477 (0.073), still not better than guessing.

## Limits

- **The label belongs to the outlet, not to the article.** "Fake" means "from an outlet listed as unreliable". No article was fact-checked. A model may learn to recognise outlets instead of false news.
- **There are only 31 outlets.** For the label, this is closer to 31 examples than to 11,961. The 50 splits use the same outlets again, so they are not independent.
- **One feature carries the thesis split.** `evt_has_cluster` says whether the topic group of an article holds articles from at least two outlets. Without it, LightGBM falls from 0.783 to 0.444 and Random Forest from 0.754 to 0.412. This feature was also computed on all articles, test articles included (without labels).
- **A simple rule does as well.** "A longer title means fake" has an AUC of 0.819 on the thesis split. But this direction was read from all outlets. If it is learned from the training articles, the AUC is 0.181 there and 0.504 on average over the 50 splits. So a high score on one split proves little.
- **Why is the transformer below 0.5?** I do not know. With so few outlets, chance is possible but not proven. Turning its predictions around would not be justified.
- **Single transformer scores are unstable.** Trained again on the thesis split, it had 0.375 instead of 0.403.
- **Topic and time are mixed with the label.** All dated articles up to 2022 are, year by year, from outlets with one label only.

These models must not be used to judge articles or outlets.

## What is public here, and what is not

The article texts belong to their publishers and name real people, so they are not here. **The outlets are coded as O01 to O31**, because the labels are my own list and were not checked by a second person.

| Here | Not here |
|---|---|
| Saved scores of all models, without a link to single articles | Articles, titles, dates, links |
| The 50 splits, with coded outlets | Names of the outlets, and the random seeds that would reveal them |
| All results and figures, and the code that checks them | Trained models |
| The method code, [for reading](method/README.md) | |

More about the data: [data/README.md](data/README.md). All results: [results/RESULTS.md](results/RESULTS.md).

## Check the results yourself

You need Python 3.12, but no GPU.

```bash
git clone https://github.com/Rubens778/albanian-fake-news-unseen-outlets
cd albanian-fake-news-unseen-outlets
pip install -r requirements.txt
python scripts/check_results.py        # computes the AUC values again from the saved scores, a few seconds
python scripts/make_figures.py         # draws the figures again
python -m pytest                       # tests, also of the numbers on this page
```

You cannot train the models again without the articles.

## Method in short

- **Splits by outlet.** Each of the 50 splits has 19 outlets for training, 5 for validation and 7 for the test. All models use the same splits.
- **Leave one outlet out.** As a second test, each of 29 outlets is held out once. The AUC is 0.537 for LightGBM and 0.498 for Random Forest (hand-made features only), and 0.506 for the transformer.
- **Classical models.** 34 hand-made features, such as punctuation, emotional words and signs of clickbait, and 50 features from short character sequences.
- **Transformer.** XLM-RoBERTa-large turns each article into a list of numbers. A small network learns the label from them, with five random seeds.

## Files

```text
data/         totals, coded outlets, the 50 splits
evaluation/   reads the saved scores and computes the AUC
results/      all results, saved scores and figures
scripts/      check, figures, results page
method/       code of the models and splits, for reading
tests/        tests
```

This is a public version of my graduation project at the University of New York Tirana (2026). I give no licence for the code.
