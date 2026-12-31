# Machine Learning and Deep Learning Lab

A portfolio of 16 technical learning projects spanning predictive modeling, text and image processing, recommendation, forecasting, reinforcement learning, and applied statistics.

## Project catalog

| Category | Implementation | Use case | Methods | Libraries |
| --- | --- | --- | --- | --- |
| Regression | [Used car pricing](regression/used-car-pricing/used_car_pricing.py) | Estimate used-car prices | Linear, decision-tree and random-forest regression | pandas, scikit-learn, Matplotlib, seaborn |
| Classification | [Loan repayment risk](classification/loan-repayment-risk/loan_repayment_risk.py) | Flag borrower repayment risk | Random forest and gradient boosting | pandas, scikit-learn |
| Classification | [Wearable activity](classification/wearable-activity/wearable_activity.py) | Distinguish walking from running with wearable data | Gaussian naive Bayes with accelerometer and gyroscope ablations | pandas, scikit-learn |
| Classification | [College sector](classification/college-sector/college_sector.py) | Classify colleges by public or private sector | Linear SVM, standardization and SVM grid search | pandas, scikit-learn |
| Classification | [Glass type](classification/glass-type/glass_type.py) | Identify glass types from composition measurements | Decision tree, K-fold validation and random-forest grid search | pandas, scikit-learn, Matplotlib, seaborn |
| Classification | [Letter recognition](classification/letter-recognition/letter_recognition.py) | Recognize letters from extracted shape features | AdaBoost with two decision-tree depths | pandas, scikit-learn, Matplotlib |
| Unsupervised learning | [Driver segmentation](unsupervised-learning/driver-segmentation/driver_segmentation.py) | Group drivers by distance and speeding behavior | K-means and elbow analysis | pandas, scikit-learn, Matplotlib, seaborn |
| Unsupervised learning | [Digit feature reduction](unsupervised-learning/digit-feature-reduction/digit_feature_reduction.py) | Measure the effect of feature compression on digit recognition | PCA at 95% explained variance and logistic regression | NumPy, scikit-learn, Matplotlib |
| Computer vision | [Image color segmentation](computer-vision/image-color-segmentation/image_color_segmentation.py) | Segment photos into dominant color regions | K-means on RGB pixels | Pillow, NumPy, scikit-learn, Matplotlib |
| Recommendation systems | [Book recommender](recommendation-systems/book-recommender/book_recommender.py) | Suggest titles using reader ratings | Nearest-neighbor collaborative filtering on a user–book matrix | pandas, scikit-learn |
| Natural language processing | [Airline tweet sentiment](natural-language-processing/airline-tweet-sentiment/airline_tweet_sentiment.py) | Triage airline customer feedback by sentiment | Text cleaning, TF-IDF and logistic regression | pandas, scikit-learn, Matplotlib |
| Natural language processing | [Wine review vectorization](natural-language-processing/wine-review-vectorization/wine_review_vectorization.py) | Represent tasting notes for search or downstream modeling | Tokenization, lemmatization, count vectors and TF-IDF | pandas, NLTK, scikit-learn |
| Time series | [Seaplane demand](time-series/seaplane-demand/seaplane_demand.py) | Forecast monthly passenger demand | ARIMA(2, 1, 2) with a 12-month horizon | pandas, statsmodels, Matplotlib |
| Reinforcement learning | [Lunar lander](reinforcement-learning/lunar-lander/lunar_lander.py) | Learn landing control in a physics simulator | PyTorch policy network trained with REINFORCE | Gymnasium with Box2D extras, PyTorch, NumPy |
| Reinforcement learning | [Logistics routing](reinforcement-learning/logistics-routing/logistics_routing.py) | Learn routes between locations in a logistics network | Tabular Q-learning with an embedded environment | NumPy |
| Applied statistics | [India trade analysis](applied-statistics/india-trade-analysis/india_trade_analysis.py) | Compare trade partners and commodity flows | Grouped totals, commodity averages and annual trade trends | pandas, Matplotlib, Excel writer engine (openpyxl or XlsxWriter) |

## Setup

Use an existing Python environment with the libraries listed for the project. The selected sources provide no dependency manifests, and versions have not been tested together. For a future run, change into the project's directory and run `python <script-name>.py` using the filename linked in the catalog. Plotting projects can require a graphical backend. The Lunar Lander script explicitly requests a visible window.

## Input data

The 17 local input files are alongside their scripts under the filenames below. CSVs are comma-delimited with headers unless specified. The files are local copies of the supplied course inputs. The repository owner has confirmed permission to publicly redistribute these 17 supplied inputs. Use the included data responsibly and respect applicable data-use terms. Ignore rules cover additional local datasets and generated outputs. The tweet exports, participant records and reader data contain user-related fields.

- **Used car pricing**. `cars.csv` with `year`, `brand`, `model_name`, `price`, `distance_travelled(kms)`, `fuel_type`, `city`, `brand_rank`, `car_age`.
- **Loan repayment risk**. `loan_borowwer_data.csv` with `credit.policy`, `purpose`, `int.rate`, `installment`, `log.annual.inc`, `dti`, `fico`, `days.with.cr.line`, `revol.bal`, `revol.util`, `inq.last.6mths`, `delinq.2yrs`, `pub.rec`, `not.fully.paid`.
- **Wearable activity**. `run_or_walk.csv` in this column order because the main feature selection is positional: `date,time,username,wrist,activity,acceleration_x,acceleration_y,acceleration_z,gyro_x,gyro_y,gyro_z`.
- **College sector**. `College.csv` with `Private` as the label and numeric `Apps`, `Accept`, `Enroll`, `Top10perc`, `Top25perc`, `F.Undergrad`, `P.Undergrad`, `Outstate`, `Room.Board`, `Books`, `Personal`, `PhD`, `Terminal`, `S.F.Ratio`, `perc.alumni`, `Expend`, `Grad.Rate`.
- **Glass type**. `glass.csv` with `RI`, `Na`, `Mg`, `Al`, `Si`, `K`, `Ca`, `Ba`, `Fe`, `Type`.
- **Letter recognition**. `letterCG.data`, whitespace-delimited with a header row `Class x-box y-box width high onpix x-bar y-bar x2bar y2bar xybar x2ybr xy2br x-ege xegvy y-ege yegvx`. The `estimator` argument requires scikit-learn 1.2 or later.
- **Driver segmentation**. `driver-data.csv` with `id`, `mean_dist_day`, `mean_over_speed_perc`. Writes `clustered_driver_data.csv`.
- **Digit feature reduction**. Uses the local dataset bundled with scikit-learn via `load_digits`.
- **Image color segmentation**. Uses the supplied RGB image `dogs.jpeg`. A replacement should be an RGB JPEG with the same filename. Memory use grows with image size.
- **Book recommender**. Comma-delimited Latin-1 Book-Crossing extracts. `BX-Book-Ratings.csv` uses `user_id,isbn,rating`; `BX-Books.csv` uses `isbn,book_title,book_author,year_of_publication,publisher`; `BX-Users.csv` uses `user_id,Location,Age`. Each read is capped at 10,000 rows. The original semicolon-delimited distribution needs conversion to match these extracts.
- **Airline tweet sentiment**. `Tweets-train.csv` and `Tweets-test.csv`, each with `text` and `airline_sentiment` (negative, neutral or positive). Use the authorized split to preserve the original evaluation setup. Writes two cleaned CSVs.
- **Wine review vectorization**. `Wine.csv` with `description`. NLTK resources must already be available locally (`stopwords`, `wordnet`, and `punkt` or `punkt_tab` depending on the NLTK version). Dense vectors can use substantial memory. Writes two CSVs.
- **Seaplane demand**. `SeaPlaneTravel.csv` with chronological monthly dates in `Month` and numeric counts in `#Passengers`.
- **Lunar lander**. Simulation only. Requires Gymnasium with `LunarLander-v3` (1.0 or later), working Box2D and a display for human rendering. Trains for up to 1,000 episodes.
- **Logistics routing**. Uses an embedded route network and trains for 1,000 episodes. The greedy route loop has no step cap, so a poorly learned policy could cycle.
- **India trade analysis**. `2018-2010_export.csv` and `2018-2010_import.csv`, each with `HSCode`, `Commodity`, `value`, `country`, `year`. Writes an Excel workbook.

## Validation and limitations

- Offline validation on Python 3.14.6 passed syntax parsing for 19 Python files (16 entry points and three helper modules). Markdown project links, the file inventory and a pattern-based credential scan passed.
- The selected implementations are Python scripts. No notebooks qualified for inclusion, so notebook format and output checks were inapplicable.
- The 13 file-based projects have their required inputs locally. The digits loader and the two simulation projects use local package data or embedded environments. No generated reports or weights are included.
- Input validation passed for 15 CSVs (strict parsing and consistent row widths), one whitespace-delimited table (consistent row widths) and one JPEG (file markers). All 17 copies matched their originals byte for byte.
- Dependency imports, plotting, training and evaluation were not executed. No performance or environment compatibility results are claimed. In loan risk, imputation and encoding are fitted before the split, so its evaluation can leak information from held-out rows. The original evaluation code is retained.

## Acknowledgment

The author developed these projects with ChatGPT assistance as part of a course training.
