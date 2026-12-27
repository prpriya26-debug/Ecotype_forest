# EcoType · Forest cover prediction

EcoType predicts the dominant forest cover at a location from 12 cartographic inputs. Enter terrain measurements, select a wilderness area and soil type, and the Streamlit app returns one of seven cover types.

The tuned Random Forest achieved **96.47% accuracy** and **92.19% macro F1** on 29,178 held-out observations from the GUVI course dataset.

[Run the app](#run-the-app) · [Model comparison](#model-comparison) · [Evaluation report](results/summary.txt)

## Run the app

The repository includes the [trained model](ecotype.pkl). You can run predictions without downloading the CSV or training the classifiers.

From the project directory, create a virtual environment and install the [pinned dependencies](requirements.txt). The following commands use Windows PowerShell and Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit, typically [http://localhost:8501](http://localhost:8501).

**Try a prediction.** Leave the default values in place and click **Predict forest cover**. The included model returns **Lodgepole Pine**. Change elevation from 2,968 m to 3,500 m and press Enter. The previous result clears. Click **Predict forest cover** again to see **Spruce/Fir**. This example checks how the app responds when one input changes.

## Inputs and predictions

The defaults come from one observed record in Wilderness Area 1 with Soil Type 29, the most common pairing in the development data.

| Input | What to enter |
| --- | --- |
| Elevation | Height above sea level in metres |
| Aspect | Direction the slope faces, from 0° to 360° |
| Slope | Terrain steepness, from 0° to 90° |
| Horizontal distance to hydrology | Distance to the nearest surface water in metres |
| Vertical distance to hydrology | Height relative to the water in metres. Negative values mean below water level. |
| Horizontal distances to roadways and fire points | Two distances in metres, one to the nearest road and one to the nearest fire point |
| Hillshade at 9 am, noon and 3 pm | Three illumination values, each from 0 to 255 |
| Wilderness area and soil type | Select the two category codes from the dropdowns |

The [app](app.py) uses the fitted pipeline and target encoder stored in `ecotype.pkl` to display **Aspen**, **Cottonwood/Willow**, **Douglas-fir**, **Krummholz**, **Lodgepole Pine**, **Ponderosa Pine** or **Spruce/Fir**. Keep [features.py](features.py) alongside the app because it defines the numeric transformer used by the saved pipeline.

## Model comparison

All five classifiers used the same stratified validation set. Each model name links to its confusion matrix.

| Classifier | Validation accuracy |
| --- | ---: |
| [Random Forest](results/Random_Forest.png) | **94.89%** |
| [Decision Tree](results/Decision_Tree.png) | 93.16% |
| [XGBoost](results/XGBoost.png) | 91.48% |
| [K-Nearest Neighbors](results/KNN.png) | 87.90% |
| [Logistic Regression](results/Logistic_Regression.png) | 65.47% |

Random Forest led the [validation comparison](results/accuracy.png). Three-fold grid search on the combined training and validation data selected `max_features=0.5` over `sqrt`, with **95.82% mean cross-validation accuracy**. The final model was refitted on all 116,712 development rows before evaluation on the test set.

### Reading the results

Lodgepole Pine accounts for **70.65%** of observations. Overall accuracy therefore gives this class considerable weight. Macro F1 gives each cover type equal weight and helps show how well the model handles less common classes.

The final model identified **97.70%** of actual Lodgepole Pine observations and **86.34%** of actual Ponderosa Pine observations, the lowest recall among the seven classes. The matrix shows actual classes by row and predictions by column.

![Final Random Forest confusion matrix with counts for all seven cover types](results/Final_holdout.png)

The split was random and stratified by cover type. These scores describe performance on similar records from the supplied dataset. Performance in a new geographic region remains untested.

## Reproduce the training run

The original GUVI **`cover_type.csv`** is excluded from Git. Place it in the project directory or supply its path to [train.py](train.py). The script expects **145,890 data rows**, 13 columns and seven distinct values in `Cover_Type`. The supplied CSV contains 145,891 lines including its header. The brief lists 145,891 rows. All 145,890 observations in the supplied file were used.

With the environment created above, run the following command from the project directory. **Training replaces `ecotype.pkl` and regenerates the reports and plots in [results/](results/).**

```powershell
.\.venv\Scripts\python.exe train.py cover_type.csv
```

### Training workflow

1. **Inspect the data.** The supplied CSV had no missing values or duplicate rows. Explore the [class counts](results/classes.png), [histograms](results/histograms.png), [boxplots](results/boxplots.png) and [correlations](results/correlations.png).
2. **Split the observations.** With seed 42, stratified sampling assigns 87,534 rows to training, 29,178 to validation and 29,178 to testing.
3. **Prepare the inputs.** The pipeline uses median and mode imputation, standardizes numeric inputs and one-hot encodes categories. It clips numeric outliers using IQR bounds while retaining the full elevation range. On the training split, IQR clipping reduced vertical distance to hydrology skewness from 1.772 to 0.864 and morning hillshade skewness from −1.281 to −0.734. All ten numeric features then had absolute skewness below 1, so no signed log transformation was needed.
4. **Balance and select features.** RandomOverSampler balances only training rows. A Random Forest ranks the encoded predictors, retaining 30 in the final pipeline. Elevation, distance to roadways and distance to fire points led the [baseline importance ranking](results/importance.png).
5. **Compare, tune and evaluate.** Each cross-validation fold fits its own preprocessing, resampling and selection steps. The [full report](results/summary.txt) includes precision, recall, F1 and support for every class.
