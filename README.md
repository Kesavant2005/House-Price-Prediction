# House Price Prediction Using Machine Learning Models
![House Price Prediction](housepriceprediction.png)

## BUSINESS CASE:
### Based on the given housing features, the objective of this project is to predict house price using machine learning techniques.

## TASK
### Regression Task

### INTRODUCTION:
House price prediction is an important problem in the real estate domain. The value of a house depends on multiple factors such as location, size, number of rooms, and other structural features. Accurate prediction of house prices helps buyers, sellers, and real estate companies make informed decisions.
With the increasing availability of historical housing data, machine learning techniques can be used to analyze patterns and relationships between different features and house prices. This project focuses on using machine learning models to predict house prices based on various property-related attributes.

## DOMAIN ANALYSIS

### DATA FIELDS:

1. Property and location details: MSSubClass, MSZoning, Neighborhood, LotArea, LotFrontage, LotShape, LotConfig, LandContour, LandSlope  

2. Access and utilities: Street, Alley, Utilities  

3. Building structure and style: BldgType, HouseStyle, OverallQual, OverallCond  

4. Construction and renovation details: YearBuilt, YearRemodAdd, RoofStyle, RoofMatl, Foundation  

5. Exterior and material quality: Exterior1st, Exterior2nd, MasVnrType, MasVnrArea, ExterQual, ExterCond  

6. Basement features: BsmtQual, BsmtCond, BsmtExposure, BsmtFinType1, BsmtFinType2, BsmtFinSF1, BsmtFinSF2, BsmtUnfSF, TotalBsmtSF  

7. Heating and utilities: Heating, HeatingQC, CentralAir, Electrical  

8. Living area and rooms: 1stFlrSF, 2ndFlrSF, GrLivArea, Bedroom, Kitchen, KitchenQual, TotRmsAbvGrd, Functional  

9. Bathroom details: FullBath, HalfBath, BsmtFullBath, BsmtHalfBath  

10. Garage features: GarageType, GarageYrBlt, GarageFinish, GarageCars, GarageArea, GarageQual, GarageCond, PavedDrive  

11. Outdoor and additional features: WoodDeckSF, OpenPorchSF, EnclosedPorch, ScreenPorch, PoolArea, PoolQC, Fence, MiscFeature, MiscVal  

12. Sale information: MoSold, YrSold, SaleType, SaleCondition  

13. Target variable: SalePrice - The final sale price of the property in dollars.

### CATEGORICAL VARIABLES VS TARGET VARIABLE (SALE PRICE)

#### OBSERVATION:

1. Location and property-related features such as Neighborhood, MSZoning, LotShape, and LandContour show noticeable variation in house prices, indicating the importance of location and land characteristics.

2. Structural and quality-related features including BldgType, HouseStyle, OverallQual, and OverallCond have a strong influence on house prices, where better quality houses tend to have higher prices.

3. Construction, exterior, and basement-related features such as YearBuilt, ExterQual, Foundation, BsmtQual, and BsmtExposure contribute to price differences based on construction quality and finishing.

4. Utility and facility-related features like HeatingQC, CentralAir, KitchenQual, and Functional show higher prices for houses with better internal utilities and functionality.

5. Garage, outdoor, and sale-related features including GarageType, GarageFinish, SaleType, and SaleCondition show moderate impact on final sale prices.

### NUMERICAL VARIABLES WITH RESPECT TO TARGET VARIABLE (SALE PRICE)

#### OBSERVATION:

1. Living area related features such as GrLivArea, 1stFlrSF, and 2ndFlrSF show a strong positive relationship with house prices, where larger houses tend to have higher sale prices.

2. Lot-related features including LotArea and LotFrontage indicate that houses with larger plot sizes generally have higher prices.

3. Quality and age-related features such as OverallQual, YearBuilt, and YearRemodAdd influence house prices, with newer and better-quality houses showing higher prices.

4. Basement and garage-related numerical features like TotalBsmtSF, GarageArea, and GarageCars contribute positively to house prices, indicating added value from extra space.

5. Bathroom and room-related features such as FullBath, BsmtFullBath, and TotRmsAbvGrd show moderate influence on house prices based on availability and count.

## MODEL BUILDING

Multiple regression models were built to predict house sale prices using a fully preprocessed dataset.  
The target variable **SalePrice** was log-transformed to handle right skewness and improve model stability.  
Both simple and advanced models were trained to compare linear, regularized, tree-based, ensemble, and neural network approaches.

### Models Implemented

1. Linear Regression  
2. Ridge Regression (tuned & untuned)  
3. ElasticNet Regression (tuned & untuned)  
4. Decision Tree Regressor (tuned & untuned)  
5. Random Forest Regressor (tuned & untuned)  
6. Gradient Boosting Regressor (tuned & untuned)  
7. AdaBoost Regressor (tuned & untuned)  
8. XGBoost Regressor (tuned & untuned)  
9. KNeighbors Regressor (tuned & untuned)  
10. Artificial Neural Network Regressor (tuned & untuned)  

Hyperparameter tuning was performed using **GridSearchCV** and **RandomizedSearchCV** to improve generalization and reduce overfitting.

## MODEL EVALUATION

Models were evaluated using multiple regression metrics to ensure robustness and consistency:

- **MAE (Mean Absolute Error)**  
- **MSE (Mean Squared Error)**  
- **RMSE (Root Mean Squared Error)**  
- **R2 Score**  
- **Adjusted R2**  
- **Cross-Validation R2 Scores**  

Cross-validation confirmed that models were not overfitting and performed consistently across different data splits.

## RESULTS AND INSIGHTS

- Linear models performed exceptionally well due to the strong linear relationship between key features such as **OverallQual**, **GrLivArea**, and **TotalBsmtSF** with house prices.  
- Regularized models (**Ridge**, **ElasticNet**) handled multicollinearity effectively but did not significantly outperform Linear Regression.  
- Tree-based and ensemble models captured non-linear patterns but showed slightly higher error variance.  
- Neural Network and KNN models required extensive tuning and did not consistently outperform simpler models.  
- Feature engineering and preprocessing played a larger role in improving performance than increasing model complexity.

## CONCLUSION

### Best Model for House Price Prediction

**Linear Regression** emerged as the best-performing and most reliable model.

**Key Reasons:**

- Achieved the **lowest error values** (MAE, MSE, RMSE)  
- Delivered **high R2 (~ 0.91)** and strong **Adjusted R2**  
- Showed **stable cross-validation performance**  
- Highly **interpretable**, **robust**, and **production-ready**  

Although advanced ensemble models like Gradient Boosting, XGBoost, and Random Forest showed competitive results, Linear Regression provided the best balance of accuracy, stability, interpretability, and generalization.

