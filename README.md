# What Drives the Price of a Car?

UC Berkeley ML/AI Professional Certificate, Practical Application II (Module 11).

**Notebook:** [notebooks/prompt_II.ipynb](notebooks/prompt_II.ipynb)

**AI Use:** Collaborated with Claude model Opus 5.5 to further understanding of course material and deliver better model.

## Business problem

A group of used car dealers wants to know which features make a used car more or less expensive, so they can decide which cars to stock and how to price them. Using 426,880 used car listings from Kaggle, I cleaned the data, built several regression models that predict price from a car's features, and turned the results into recommendations for the dealers. The work follows the CRISP-DM process.

## Data and preparation

* **Source:** `data/vehicles.csv` (426,880 listings, 18 columns).
* **Removed:** listings under \$1,001 (placeholders such as \$0) or over \$400,000 (data entry errors), model years before 1980, odometer readings under 400 or over 442,413 miles, and 43,887 exact duplicate listings. That leaves **317,935 listings**.
* **Dropped columns:** `id` and `VIN` (identifiers), `size` (72% missing) and `paint_color` (little price signal), `region` and `state` (too many categories for their value), and `model` (24,000+ unstandardized free-text values).
* **Kept features:** year, odometer, manufacturer, condition, cylinders, fuel, title status, transmission, drive and type. Missing values in categorical features are kept as their own `unknown` category.
* **Target:** log of price, because price is strongly right-skewed and errors on a log scale are percentages.

## Models

All models use the same 80/20 train/test split and 5-fold cross-validation, with one-hot encoding and scaling inside a scikit-learn pipeline.

| Model | Tuned with grid search | CV R² (log price) | Test R² (log price) | Test mean abs. error | Test median abs. error |
|---|---|---|---|---|---|
| Baseline (predict the mean) | none | 0.000 | 0.000 | \$11,277 | \$8,615 |
| Linear regression | none | 0.752 | 0.754 | \$4,949 | \$3,009 |
| **Ridge (selected)** | alpha, polynomial degree of year and odometer | **0.777** | **0.778** | **\$4,878** | **\$2,837** |
| Lasso | alpha, polynomial degree | 0.757 | 0.759 | \$4,996 | \$2,994 |

**Why these metrics:** R² shows how much of the variation in price the model explains. Mean and median absolute error, converted back to dollars, show how far off a price estimate typically is.

The selected Ridge model does not quite meet the success criteria set at the start (R² of 0.80 and average error under \$4,000 (set arbitreraly as goal)), so it should be used as a pricing guide alongside the dealer's judgment.

![Model comparison](images/model_comparison.png)

## Findings

Estimated effects, holding all other features equal:

* **Age is the biggest driver.** Each newer model year adds about **10%** to the price.
* **Mileage is second.** Each extra 10,000 miles takes off about **3.4%** over the first 100,000 miles, and the drop flattens after that.
* **Diesel** cars sell for about **double** an equivalent gas car.
* **Pickups and trucks** sell for about **35% more** than sedans, and **4wd** for about **23% more** than front-wheel drive.
* **Titles:** salvage titles cut price by about **27%**, rebuilt by about **22%**.
* **Condition:** fair condition cuts price by about **40%**, while excellent or like-new adds only about **10%** over good.
* **Brand matters less** than the factors above. Lexus, Audi and Toyota carry a premium over Ford; Mitsubishi, Kia and Hyundai sell at a discount.

![Year and mileage effects](images/year_mileage_effects.png)

![Category effects](images/category_effects.png)

![Feature importance](images/feature_importance.png)

## Recommendations

1. Buy newer, lower-mileage inventory.  These two features explain most of the price.
2. Prioritize diesel trucks, pickups and 4wd vehicles, which sell at a large premium.
3. Insist on clean titles.
4. Don't pay much extra for "excellent" over "good" condition, but avoid fair-condition cars.
5. Use the model as a starting point for pricing, then adjust for the local market. Its typical error is about \$2,800.

## Next steps

* Standardize the free-text model names so the exact model can be used as a feature.
* Add location in a simplified form, since prices vary by market.
* Train non-linear models such as decision trees.
* Retrain regularly as the used car market changes.
* Consider removing exotic and clasic cars as their value is not aligned with features of regular every day cars.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── data/
│   └── vehicles.csv          raw Kaggle data
├── images/                   figures used in the notebook and this README
└── notebooks/
    └── prompt_II.ipynb       full CRISP-DM analysis
```

## How to run

* **Google Colab:** upload this folder to Google Drive as `MyDrive/berkeley-ai-used-car-maximize-value-V1`, open `notebooks/prompt_II.ipynb` in Colab, and run all cells. The first cell mounts Google Drive. A full run takes about 5 minutes.
* **Locally:** `pip install -r requirements.txt`, then open the notebook from the `notebooks/` folder.
