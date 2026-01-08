# Customer-Churn-Prediction:
App Demo: https://customer-churn-prediction-k9cg.onrender.com/

  Customer churn refers to the phenomenon where customers or subscribers stop doing business with a company or discontinue its services.

  In the highly competitive telecommunications industry, customers have multiple service providers to choose from and can easily switch between them. As a result, telecom companies experience an annual churn rate ranging from 15% to 25%.

## **Why is Customer Churn so important?**

  Customer churn is a critical business metric because retaining existing customers is significantly more cost-effective than acquiring new ones.

  For the company analyzed in this project, the churn rate is approximately 26.5%, leading to a financial loss of nearly $2,862,927. Such losses highlight the urgent need for effective churn management strategies.

  Providing individualized retention strategies for every customer is impractical due to the large customer base and high operational costs. However, if a company can accurately predict which customers are most likely to churn, it can focus its retention efforts specifically on these high-risk customers, maximizing return on investment.

  The ultimate objective is to strengthen customer loyalty, expand market reach, and improve long-term profitability. Success in the telecom sector depends heavily on understanding customer behavior and proactively addressing dissatisfaction.

  To detect early warning signs of churn, companies must develop a comprehensive view of customer interactions across   multiple channels. By addressing churn effectively, organizations can not only maintain their competitive position but also achieve sustainable growth. A larger and more loyal customer base reduces onboarding costs and increases overall profitability. Therefore, reducing customer attrition and implementing efficient retention strategies are central to business success.

## Final Customer Churn Prediction Web App
<img src=https://github.com/atharvaingale88/Customer-Churn-Prediction/blob/main/Images/Web%20App.png>

## Objectives:

  * - Identify the percentage of customers who churn versus those who continue using active services
  * - Analyze customer data to determine key factors contributing to churn
  * - Develop and select the most effective machine learning model for accurately classifying churn and non-churn customers

### The dataset includes information about:

- Customers who left within the last month – the column is called Churn
- Services that each customer has signed up for – phone, multiple lines, internet, online security, online backup, device protection, tech support, and streaming TV and movies
- Customer account information – how long they’ve been a customer, contract, payment method, paperless billing, monthly charges, and total charges
- Demographic info about customers – gender, age range, and if they have partners and dependents

### Implementation:

**Libraries:** sklearn, Matplotlib, pandas, seaborn, NumPy, Xgboost, SHAP, FastAPI, Pydantic, Uvicorn

## Exploratory Data Analysis (EDA)

> Approximately 26.6% of customers churned, indicating a relatively high attrition rate.

<p align="center">
<img src="https://github.com/atharvaingale88/Customer-Churn-Prediction/blob/main/Images/gender.png" width="600" height="300"/>
</p>

> Gender does not have a significant impact on churn likelihood.

<p align="center">
<img src="https://github.com/atharvaingale88/Customer-Churn-Prediction/blob/main/Images/Contract.png" width="600" height="300"/>
</p>

> Customers on month-to-month contracts exhibit substantially higher churn compared to those on one-year or two-year contracts.

<p align="center">
<img src="https://github.com/atharvaingale88/Customer-Churn-Prediction/blob/main/Images/PaymentMethod.png" width="600" height="300"/>
</p>

> A large proportion of churned customers use Electronic Check as their payment method.
> Customers using Credit Card (automatic), Bank Transfer (automatic), or Mailed Check are less likely to churn.

<p align="center">
<img src="https://github.com/atharvaingale88/Customer-Churn-Prediction/blob/main/Images/InternetService.png" width="600" height="300"/>
</p>

> Customers subscribed to Fiber Optic internet service show a higher churn rate, suggesting potential dissatisfaction with service quality or pricing.
> DSL users, while forming a larger portion of the customer base, demonstrate comparatively lower churn rates.

<p align="center">
<img src="https://github.com/atharvaingale88/Customer-Churn-Prediction/blob/main/Images/Dependents.png" width="600" height="300"/>
</p>

> Customers without dependents are more likely to churn than those with dependents.

<p align="center">
<img src="https://github.com/atharvaingale88/Customer-Churn-Prediction/blob/main/Images/PaperlessBilling.png" width="600" height="300"/>
</p>

> Customers enrolled in paperless billing show higher churn tendencies.

<p align="center">
<img src="https://github.com/atharvaingale88/Customer-Churn-Prediction/blob/main/Images/MonthlyCharges.png" width="600" height="300"/>
</p>

> Higher monthly charges are strongly correlated with increased churn probability.

<p align="center">
<img src="https://github.com/atharvaingale88/Customer-Churn-Prediction/blob/main/Images/Tenure.png" width="600" height="300"/>
</p>

> New customers (low tenure) are significantly more likely to churn than long-term customers.

## Modelling

Given the non-linear nature of customer behavior, a tree-based ensemble approach was chosen for churn prediction. The dataset was split into 80% training data and 20% validation data, ensuring prevention of data leakage.

XGBoost classifier was trained and optimized because it has given better f1 score than random forest and gradient boosing classifier. Hyperparameter optimization was performed using Randomized Search Cross-Validation, balancing model performance while avoiding overfitting.

Model Performance

- F1 Score: 0.62

- ROC-AUC: 0.84

Feature importance analysis further validated the influence of contract type, tenure, payment method, and monthly charges on churn prediction.



## Explainability

Shap values (SHapley Additive exPlanations) is a game theoretic approach to explain the output of any machine learning model. In below plot we can see that which features are affecting the output of model.



## Web Application

The final churn prediction model is deployed as an interactive web application, where by inputing customer details we can predict churn probability.

### Architecture Overview:

- Backend: FastAPI-based REST API
- Frontend: HTML, CSS, and JavaScript
- Model Serving: Serialized XGBoost model (Model.pkl)
- Data Validation: Pydantic schemas

### Backend (FastAPI):

- A GET endpoint (/) to serve the frontend interface

- A POST endpoint (/predict) that:
    - Accepts structured customer input
    - Applies categorical encoding mappings
    - Performs churn prediction and probability estimation
    - Returns a JSON response with predicted churn status and probability

### Frontend:

- Input customer demographic, service, and billing details
- Toggle binary features (e.g., Senior Citizen, Partner, Paperless Billing)
- Submit data asynchronously using fetch()
- View churn predictions and probabilities with clear visual feedback

## End-to-End Flow

1. User enters customer information in the browser
2. Data is sent to the FastAPI backend as JSON
3. Backend encodes features and runs model inference
4. Churn prediction and probability are returned instantly
5. Results are displayed dynamically on the UI


## How to Run

#### Clone the Repository

- git clone <https://github.com/atharvaingale88/customer-churn-prediction.git>
- cd customer-churn-prediction

#### Create Virtual Environment

- python -m venv venv
- source venv/bin/activate  # Windows: venv\Scripts\activate

#### Install Dependencies

- pip install -r requirements.txt

#### Run the Application

- uvicorn app:app --reload