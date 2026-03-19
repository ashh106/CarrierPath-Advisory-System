import os
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "encoders.pkl")
DATA_PATH = os.path.join(BASE_DIR, "stud.csv")

categorical_columns = [
    'Drawing','Dancing','Singing','Sports','Video Game','Acting','Travelling','Gardening','Animals','Photography',
    'Teaching','Exercise','Coding','Electricity Components','Mechanic Parts','Computer Parts','Researching',
    'Architecture','Historic Collection','Botany','Zoology','Physics','Accounting','Economics','Sociology','Geography',
    'Psycology','History','Science','Bussiness Education','Chemistry','Mathematics','Biology','Makeup','Designing',
    'Content writing','Crafting','Literature','Reading','Cartooning','Debating','Asrtology','Hindi','French','English',
    'Urdu','Other Language','Solving Puzzles','Gymnastics','Yoga','Engineering','Doctor','Pharmisist','Cycling',
    'Knitting','Director','Journalism','Bussiness','Listening Music'
]

numeric_to_category = {
    0:'Animation, Graphics and Multimedia',1:'B.Arch',2:'B.Com',3:'B.Ed',4:'B.Sc Geology',
    5:'B.Sc Nursing',6:'B.Sc Chemistry',7:'B.Sc Maths',8:'B.Sc IT',9:'B.Sc Physics',
    10:'Civil Engineering',11:'Computer Science',12:'Electrical Engg',13:'Electronics',
    14:'Mechanical Engg',15:'BA Economics',16:'BA English',17:'BA Hindi',18:'BA History',
    19:'BBA',20:'BBS',21:'BCA',22:'BDS',23:'BEM',24:'Fashion Design',
    25:'Journalism',26:'Pharmacy',27:'Tourism',28:'Visual Arts',
    29:'CA',30:'CS',31:'Civil Services',32:'Dramatic Arts',33:'Law',34:'MBBS'
}


class CareerModel:

    def __init__(self):
        self.model = None
        self.encoders = None
        self._load_or_train()

    def _load_or_train(self):
        if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
            self.model = joblib.load(MODEL_PATH)
            self.encoders = joblib.load(ENCODER_PATH)
        else:
            self._train_model()

    def _train_model(self):
        data = pd.read_csv(DATA_PATH)

        encoders = {}
        for col in categorical_columns:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col])
            encoders[col] = le

        course_encoder = LabelEncoder()
        data['Courses_label'] = course_encoder.fit_transform(data['Courses'])

        X = data[categorical_columns]
        y = data['Courses_label']

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)

        joblib.dump(model, MODEL_PATH)
        joblib.dump(encoders, ENCODER_PATH)

        self.model = model
        self.encoders = encoders

    def predict(self, user_input: dict):
        df = pd.DataFrame([user_input])

        for col in categorical_columns:
            if col not in df:
                df[col] = 0

        df = df[categorical_columns]

        prediction = self.model.predict(df)[0]

        return {
            "predicted_course": numeric_to_category.get(prediction, "Unknown"),
            "confidence": float(max(self.model.predict_proba(df)[0]))
        }


# Singleton instance (VERY IMPORTANT)
career_model = CareerModel()