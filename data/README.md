# Data

The articles are not published. This folder holds only what is needed to check the results.

| File | Content |
|---|---|
| `totals.json` | Number of articles and outlets, in total, by label and by country |
| `outlets.csv` | Code of each outlet (O01 to O31) and its label |
| `splits.json` | The 50 splits: which coded outlets are used for training, validation and test |

The codes are random. They are not in the order of names or sizes.

## Where the articles came from

- A scraper collected 13,509 articles from 32 outlets in May 2026. After removing texts in other languages, very short texts and
  copies, 11,961 articles from 31 outlets were left.
- They are not a random sample of what the outlets publish, and the outlets were chosen by hand.

| | Outlets | Articles |
|---|---|---|
| Labelled real | 18 | 6,676 |
| Labelled fake | 13 | 5,285 |
| Albania | 22 | 10,150 |
| Kosovo | 9 | 1,811 |

## Labels

- **One label per outlet.** "Fake" means "from an outlet that I listed as unreliable". It does not mean that an article is false.
- I set the labels by hand. The reasons have no links to sources, and no second person checked them. This is why the names are not published.

## Known problems

- **Outlet and label cannot be separated.** A model that recognises the outlet also knows the label. A simple text model names the right
  one of 29 outlets for 52% of the articles, even after media names and footers were removed. Always naming the largest outlet would
  give about 5%.
- **Time is mixed with the label.** Every publication year up to 2022 has articles with one label only.
- **Copies.** Some articles appear in several outlets, also with opposite labels. Leaving out test articles with a very similar article in
  training or validation changes no score in the first table of the main README by more than 0.004.
- **No publication date** is known for 1,046 articles.

## Why the articles are not here

The texts belong to their publishers, and I have no permission to publish them. They also name real people, for example in reports about
crimes and accidents.
