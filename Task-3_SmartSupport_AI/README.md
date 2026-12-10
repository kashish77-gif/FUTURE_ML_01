
# SmartSupport AI – IT Support Ticket Classification

## About the Project

SmartSupport AI is a machine learning project developed to classify IT support tickets automatically.

In companies, IT teams receive many support requests related to software, computers, email, file servers, and user accounts. Handling these requests manually can take time.

So, I developed this project to predict the category of an IT support ticket and assign its priority as High, Medium, or Low.

## Features

- Predicts the category of an IT support ticket.
- Assigns High, Medium, or Low priority.
- Uses machine learning and NLP techniques.
- Simple web interface using Flask.
- Shows prediction results after submitting a ticket.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Linear SVM
- Flask
- HTML
- CSS
- Joblib
- Jupyter Notebook

## Dataset

I used the IT Support Ticket Classification dataset from Zenodo.

Dataset Link: https://zenodo.org/records/8176799

The dataset contains IT support ticket descriptions with their categories.

The project uses the following six categories:

1. Fileservice
2. Support general
3. Software
4. O365
5. Active Directory
6. Computer-Services

The EOL category was removed because it had only two examples, which were not sufficient for reliable model training.

After preprocessing and duplicate handling, 1,480 records were used for model training and testing.

## Project Workflow

1. Collected and loaded the dataset.
2. Checked missing values and duplicate records.
3. Cleaned and prepared the ticket descriptions.
4. Converted text into numerical features using TF-IDF.
5. Trained Logistic Regression and Linear SVM models.
6. Compared their performance.
7. Selected Linear SVM as the final model.
8. Saved the trained model using Joblib.
9. Created a Flask web application for predictions.

## Model Results

The Linear SVM model gave better results than Logistic Regression on my test dataset.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 75.08% |
| Macro F1-score | 71.94% |
| Weighted F1-score | 75.00% |

## Priority Assignment

Priority is assigned using predefined keywords in the ticket description.

- **High:** Server downtime, critical issues, security breaches, etc.
- **Medium:** Application errors, slow performance, and general technical issues.
- **Low:** Requests that do not match the High or Medium rules.

Note: Priority assignment is rule-based. It is not predicted by a separately trained machine learning model.

## How to Run the Project

First, clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project folder:

```bash
cd Smart_support_AI
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Flask application:

```bash
python app.py
```

Open the following URL in your browser:

http://127.0.0.1:5000

## Project Structure

```text
Smart_support_AI/
│
├── app.py
├── requirements.txt
├── Data/
├── models/
│   └── ticket_classifier.pkl
├── notebooks/
│   └── SmartSupport_AI_Model.ipynb
├── static/
│   └── style.css
└── templates/
    └── index.html
```

## Limitations

- The dataset is relatively small.
- Some categories have lower prediction performance than others.
- Priority assignment depends on predefined keywords.
- The model needs more testing with real-world support tickets.

## Future Scope

- Improve model accuracy with more training data.
- Add a separate machine learning model for priority prediction.
- Store ticket details in a database.
- Add a dashboard to view ticket statistics.
- Deploy the application online.

## Developed By

**Kashish Vashishta**

B.Tech – Computer Science Engineering